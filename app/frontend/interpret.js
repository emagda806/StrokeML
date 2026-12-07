/* Słowna i liczbowa interpretacja wyniku modelu na karcie wyniku.
   Plik zawiera samą logikę, bez odwołań do elementów strony (DOM). Dzięki temu ten sam kod działa
   w przeglądarce (jako window.Interpret) i w Node, gdzie sprawdzają go testy (tests/frontend/interpret.test.cjs).

   Wartości SHAP przychodzą z backendu w skalibrowanej skali log-odds, która dla lekarza jest mało czytelna.
   Na ekranie każdy czynnik ma więc przesunięcie ryzyka w punktach procentowych (pp). Różnica między wynikiem
   a punktem wyjścia jest dzielona między czynniki proporcjonalnie do ich wartości SHAP. Takie przesunięcia
   sumują się dokładnie do wyniku, nie zależą od kolejności czynników, a kolejność według |pp| jest taka sama
   jak według |SHAP|. */
(function (root) {
  "use strict";

  const TOP_FACTORS = 3;              // liczba czynników pokazywanych na karcie wyniku
  const SIMILAR_RATIO = [0.8, 1.25];  // w tym przedziale ryzyko jest „podobne” do populacji referencyjnej
  const MAX_TIMES = 10;               // powyżej tej krotności tekst brzmi „ponad 10 razy”

  // Funkcje pomocnicze. Sigmoida zamienia log-odds na prawdopodobieństwo.
  // num formatuje liczbę po polsku (przecinek dziesiętny), joinPl łączy listę słowem „i” przed ostatnim elementem.
  const sigmoid = (z) => 1 / (1 + Math.exp(-z));
  const num = (x, d = 1) => x.toLocaleString("pl-PL", { minimumFractionDigits: 0, maximumFractionDigits: d });
  const capitalize = (s) => s.charAt(0).toUpperCase() + s.slice(1);
  const joinPl = (items) => (items.length > 1 ? `${items.slice(0, -1).join(", ")} i ${items.at(-1)}` : items[0] || "");

  /** Punkty procentowe ze znakiem i jednym miejscem po przecinku: "+3,5 pp", "−0,7 pp", "0,0 pp". */
  function fmtPP(pp) {
    const r = Math.round(pp * 10) / 10;
    const abs = Math.abs(r).toLocaleString("pl-PL", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
    return `${r > 0 ? "+" : r < 0 ? "−" : ""}${abs} pp`;
  }

  /** Wpływ czynnika do wyświetlenia. Działa jak fmtPP, ale wartość zaokrąglona do zera ma postać „poniżej 0,1 pp”.
      Zapis „0,0 pp” sugerowałby, że czynnik w ogóle nie wpływa na wynik. */
  function fmtImpact(pp) {
    return Math.round(pp * 10) === 0 ? "poniżej 0,1 pp" : fmtPP(pp);
  }

  /** Wynik na karcie: liczba całkowita z przedrostkiem „ok.”, a dla ryzyka mniejszego niż 1% – „poniżej 1%”.
      Górna granica 99% wynika z tego, że model nigdy nie daje pewności. */
  function riskParts(p) {
    if (p < 0.01) return { prefix: "poniżej", value: "1%" };
    return { prefix: "ok.", value: `${Math.min(99, Math.round(p * 100))}%` };
  }

  /** Krotność z poprawną odmianą: „2,5 raza”, „3 razy”. Poniżej 3 z jednym miejscem po przecinku, potem całkowita. */
  function timesWords(f) {
    if (f > MAX_TIMES) return `ponad ${MAX_TIMES} razy`;
    const r = f < 3 ? Math.round(f * 10) / 10 : Math.round(f);
    return `${num(r)} ${Number.isInteger(r) ? "razy" : "raza"}`;
  }

  /** Jedno zdanie porównujące ryzyko pacjenta z częstością udaru w danych treningowych (populacja referencyjna).
      Porównanie krotnością jest łatwiejsze do odczytania niż sama wartość procentowa. */
  function comparisonSentence(p, reference) {
    const ref = `populacji referencyjnej (${num(reference * 100)}%)`;
    const ratio = p / reference;
    // 1e-9 chroni przed błędem zaokrąglenia na granicy przedziału.
    if (ratio >= SIMILAR_RATIO[0] - 1e-9 && ratio <= SIMILAR_RATIO[1] + 1e-9) return `Podobne jak w ${ref}.`;
    return ratio > 1 ? `${capitalize(timesWords(ratio))} wyższe niż w ${ref}.`
                     : `${capitalize(timesWords(1 / ratio))} niższe niż w ${ref}.`;
  }

  /** Opcje palenia w formie zależnej od płci. Bez podanej płci forma neutralna z nawiasem. */
  function smokingLabel(value, gender) {
    const f = gender === "Female", m = gender === "Male";
    switch (value) {
      case "never smoked": return f ? "Nigdy nie paliła" : m ? "Nigdy nie palił" : "Nigdy nie palił(a)";
      case "formerly smoked": return f ? "Paliła w przeszłości" : m ? "Palił w przeszłości" : "Palił(a) w przeszłości";
      case "smokes": return "Pali obecnie";
      case "Unknown": return "Brak danych";
      default: return "";
    }
  }

  /** Wiek z poprawną odmianą: „1 rok”, „63 lata”, „67 lat”, „12 lat”. Wiek ułamkowy (np. niemowlęta) – „0,5 roku”.
      Liczby kończące się na 2–4 mają formę „lata”, z wyjątkiem 12–14, które mają formę „lat”. */
  function ageText(age) {
    const a = Number(age);
    if (!Number.isInteger(a)) return `${num(a, 2)} roku`;
    if (a === 1) return "1 rok";
    const d = a % 10, dd = a % 100;
    return `${a} ${d >= 2 && d <= 4 && !(dd >= 12 && dd <= 14) ? "lata" : "lat"}`;
  }

  /** Wartość czynnika w wierszu listy. Jest krótka: BMI bez wzrostu i masy ciała, palenie w formie zależnej od płci. */
  function factorValue(c, patient) {
    if (c.feature === "age" && patient && patient.age != null) return ageText(patient.age);
    if (c.feature === "smoking_status") return smokingLabel(patient.smoking_status, patient.gender).toLowerCase();
    // Backend łączy kilka informacji znakiem „ · ”. Na liście potrzebna jest tylko pierwsza z nich.
    return String(c.value).split(" · ")[0];
  }

  /** Czynniki w kolejności |SHAP| z przesunięciem ryzyka w pp i pozycją na wykresie kaskadowym.
      Kolejność jest taka sama jak na wykresie. */
  function withPP(contributions, baseValue) {
    const sorted = [...contributions].sort((a, b) => Math.abs(b.shap) - Math.abs(a.shap));
    const sum = sorted.reduce((s, c) => s + c.shap, 0);
    // p0 to punkt wyjścia (średnia predykcja modelu), p1 to wynik pacjenta.
    const p0 = sigmoid(baseValue), p1 = sigmoid(baseValue + sum);
    // Liczba pp na jednostkę SHAP to średnie nachylenie sigmoidy między punktem wyjścia a wynikiem.
    // Gdy suma SHAP jest bliska zeru, dzielenie przez nią jest niemożliwe i przyjmowane jest nachylenie w punkcie p0.
    const slope = Math.abs(sum) > 1e-9 ? (p1 - p0) / sum : p0 * (1 - p0);
    // cum to bieżąca wartość ryzyka. Każdy czynnik przesuwa ją od from do to, co wyznacza słupek na wykresie.
    let cum = p0 * 100;
    return sorted.map((c) => {
      const pp = c.shap * slope * 100, from = cum;
      cum += pp;
      return { ...c, from, to: cum, pp };
    });
  }

  /** Lista na karcie wyniku: TOP_FACTORS najważniejszych czynników oraz zdanie o pozostałych, każdy z własnym pp. */
  function topFactors(contributions, patient, baseValue) {
    const all = withPP(contributions, baseValue).map((c) => ({
      ...c, shown: factorValue(c, patient), amount: fmtImpact(c.pp), direction: c.pp > 0 ? "up" : c.pp < 0 ? "down" : "zero",
    }));
    const top = all.slice(0, TOP_FACTORS), rest = all.slice(TOP_FACTORS);
    let restSentence = "";
    if (rest.length) {
      // Każdy czynnik jest podany osobno. Suma mogłaby wyjść bliska zeru, gdy wpływy się znoszą,
      // co sugerowałoby, że te czynniki nie grają roli.
      const items = rest.map((c) => {
        // Skróty pisane wielkimi literami (np. BMI) zostają bez zmian, pozostałe nazwy małą literą w środku zdania.
        const name = c.label === c.label.toUpperCase() ? c.label : c.label.toLowerCase();
        return `${name} ${fmtImpact(c.pp)}`;
      });
      restSentence = `Pozostałe czynniki mają mniejszy wpływ: ${items.join(", ")}.`;
    }
    return { all, top, restSentence };
  }

  // Udostępnienie funkcji: w Node przez module.exports (testy), w przeglądarce jako window.Interpret.
  const api = { TOP_FACTORS, fmtPP, fmtImpact, riskParts, timesWords, comparisonSentence, smokingLabel, ageText, factorValue, withPP, topFactors };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Interpret = api;
})(typeof window !== "undefined" ? window : globalThis);
