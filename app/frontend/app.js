/* Kalkulator ryzyka udaru mózgu – logika interfejsu.
   Interfejs jest napisany w czystym JavaScripcie, bez frameworków takich jak React. Przy jednym formularzu
   i dwóch widokach framework nie jest potrzebny, a kod pozostaje krótszy i łatwiejszy do prześledzenia.
   Wygląd odpowiada wzorcowi kalkulator-ryzyka-udaru.html. Słowna interpretacja wyniku znajduje się w interpret.js.

   Przepływ danych: lekarz wypełnia formularz, funkcja update() sprawdza pola, a gdy formularz jest kompletny,
   wysyła dane do backendu (/api/predict). Backend zwraca ryzyko i wartości SHAP, które renderResult()
   pokazuje na karcie wyniku. Zapis w historii (/api/assessments) następuje dopiero po kliknięciu przycisku. */

// Skróty do wyszukiwania elementów strony: $ zwraca pierwszy pasujący element, $$ wszystkie.
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const I = window.Interpret;

// Formatowanie liczb i dat po polsku.
const fmt = (n, d = 1) => n.toLocaleString("pl-PL", { minimumFractionDigits: d, maximumFractionDigits: d });
const fmtPct1 = (p) => `${fmt(p * 100)}%`;              // ułamek -> "6,4%"
const fmtDate = (s) => new Date(s).toLocaleString("pl-PL", { dateStyle: "medium", timeStyle: "short" });
// esc zamienia znaki specjalne HTML na bezpieczne odpowiedniki. Tekst wpisany przez użytkownika,
// np. identyfikator pacjenta, nie może zostać zinterpretowany jako kod strony.
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const sigmoid = (z) => 1 / (1 + Math.exp(-z));
// Małe ikony SVG: strzałka rozwijania oraz trójkąt kierunku wpływu (w górę – podnosi ryzyko, w dół – obniża).
const CHEV = (size) => `<svg class="chev" aria-hidden="true" focusable="false" width="${size}" height="${size}" viewBox="0 0 14 14"><path d="M5 3 L9 7 L5 11" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const TRIANGLE = (dir) => dir === "down"
  ? '<svg aria-hidden="true" focusable="false" width="12" height="12" viewBox="0 0 12 12" style="display:block"><path d="M6 11 L11 2 L1 2 Z" fill="var(--down)"/></svg>'
  : dir === "up"
    ? '<svg aria-hidden="true" focusable="false" width="12" height="12" viewBox="0 0 12 12" style="display:block"><path d="M6 1 L11 10 L1 10 Z" fill="var(--up)"/></svg>'
    : '<svg aria-hidden="true" focusable="false" width="12" height="12" viewBox="0 0 12 12" style="display:block"><rect x="1" y="5" width="10" height="2" fill="var(--neutral)"/></svg>';

/* Wywołanie backendu. Odpowiedź z błędem zamieniana jest na wyjątek z komunikatem z pola detail,
   który interfejs pokazuje lekarzowi. */
async function api(path, options = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  if (!res.ok) {
    let detail = `Błąd ${res.status}`;
    try { const body = await res.json(); detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail); } catch {}
    throw new Error(detail);
  }
  return res.json();
}

/* ================= nawigacja ================= */
/* Aplikacja ma dwa widoki: ocenę i historię. Widok wybierany jest na podstawie części adresu po znaku #,
   dzięki czemu działa przycisk „wstecz” przeglądarki, a strona nie przeładowuje się przy zmianie widoku. */

function route() {
  let view = (location.hash || "#ocena").slice(1);
  if (!["ocena", "historia"].includes(view)) view = "ocena";
  $$(".view").forEach((v) => (v.hidden = v.id !== `view-${view}`));
  $$(".tabs a").forEach((a) => (a.dataset.view === view ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
  if (view === "historia") loadHistory();
  document.title = `${view === "historia" ? "Historia ocen" : "Ocena"} – Kalkulator ryzyka udaru mózgu`;
  window.scrollTo({ top: 0 });
}
window.addEventListener("hashchange", route);

/* ================= wykres kaskadowy (HTML/CSS) ================= */

/* Wykres kaskadowy jest zbudowany z elementów HTML i stylów CSS, bez biblioteki wykresów.
   Pokazuje drogę od punktu wyjścia modelu do ryzyka pacjenta. Każdy wiersz to jeden czynnik,
   a słupek przesuwa ryzyko o wartość w punktach procentowych wyliczoną w interpret.js (withPP). */
const TICK_STEPS = [2, 4, 5, 10, 20, 25, 50];  // dopuszczalne odstępy podziałki osi w pp
const MIN_TICK_PX = 44;  // minimalny odstęp podpisów osi – żeby się nie nakładały

function renderWaterfall(root, r, factors) {
  root.innerHTML = "";
  const base = sigmoid(r.base_value) * 100, total = r.probability * 100, thr = r.threshold * 100;
  const vals = [base, total, thr, ...factors.flatMap((f) => [f.from, f.to])];
  const narrow = matchMedia("(max-width: 640px)").matches;
  const tiny = matchMedia("(max-width: 480px)").matches;  // etykiety nad słupkami (styles.css)
  // Szerokość obszaru wykresu po odjęciu kolumn z nazwami czynników i wartościami (zależy od szerokości ekranu).
  const plotW = Math.max(80, root.clientWidth - (tiny ? 64 + 24 : narrow ? 130 + 64 + 24 : 240 + 104 + 40));

  // domena: (min − 1) w dół i (max + 1) w górę do wielokrotności kroku podziałki (krok ≥ 2 pp, dobrany do szerokości)
  let lo, hi, step;
  for (step of TICK_STEPS) {
    lo = Math.max(0, Math.floor((Math.min(...vals) - 1) / step) * step);
    hi = Math.ceil((Math.max(...vals) + 1) / step) * step;
    if (((hi - lo) / step) * MIN_TICK_PX <= plotW) break;
  }
  // x zamienia wartość ryzyka na położenie w procentach szerokości wykresu.
  const x = (v) => `${((Math.min(Math.max(v, lo), hi) - lo) / (hi - lo)) * 100}%`;
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };

  // Opis tekstowy dla czytnika ekranu. Sam wykres jest graficzny, więc osoba niewidoma dostaje te same informacje słowami.
  const desc = el("p", "sr-only",
    `Wykres kaskadowy: punkt wyjścia ${fmt(base)}%, ` +
    factors.map((f) => `${f.label} ${f.shown} ${f.amount}`).join(", ") + `; ryzyko pacjenta ${fmt(total)}%. Próg przesiewowy ${fmt(thr)}%. Te same wartości w postaci tekstowej zawiera Tabela wartości pod wykresem.`);
  desc.id = "wf-desc";
  root.append(desc);

  // Warstwa tła: pionowe linie siatki i linia progu przesiewowego.
  const ov = el("div", "wf-overlay"); ov.setAttribute("aria-hidden", "true");
  for (let t = lo; t <= hi + 1e-9; t += step) { const g = el("i", "gl"); g.style.left = x(t); ov.append(g); }
  const tl = el("i", "thr"); tl.style.left = x(thr); ov.append(tl);
  root.append(ov);

  // Jeden wiersz wykresu: nazwa po lewej, obszar słupka w środku i wartość po prawej.
  const row = (cls, labHTML, outHTML, title = "") => {
    const rr = el("div", `wf-row ${cls}`); rr.setAttribute("aria-hidden", "true");
    const lab = el("div", "lab", labHTML); if (title) lab.title = title;
    const p = el("div", "plot");
    rr.append(lab, p, el("div", "out", outHTML));
    root.append(rr);
    return p;
  };

  // punkt wyjścia
  let p = row("ref", "Punkt wyjścia modelu", `${fmt(base)}%`);
  const d = el("i", "dot"); d.style.left = x(base); p.append(d);
  const c0 = el("i", "conn"); c0.style.left = x(base); c0.style.top = "calc(50% + 6px)"; c0.style.height = "calc(var(--row) - 6px - var(--bar) / 2)"; p.append(c0);

  // czynniki (kolejność |SHAP|, ta sama co w karcie wyniku)
  factors.forEach((f, i) => {
    const dir = f.direction;
    const pl = row("", `${esc(f.label)} <span class="val">· ${esc(f.shown)}</span>`,
      `<span class="${dir === "up" ? "up-t" : dir === "down" ? "down-t" : ""}">${f.amount}</span>`, `${f.label} · ${f.shown}`);
    const b = el("i", `bar ${dir}`);
    const a = Math.min(f.from, f.to), z = Math.max(f.from, f.to);
    b.style.left = x(a);
    b.style.width = `calc(${x(z)} - ${x(a)})`;
    pl.append(b);
    const c = el("i", "conn"); c.style.left = x(f.to);
    if (i === factors.length - 1) c.style.height = "calc(var(--row) - var(--bar) / 2 + 2px)";
    pl.append(c);
  });

  // wynik pacjenta
  p = row("total", "Ryzyko pacjenta", `${fmt(total)}%`);
  const dm = el("i", "diamond"); dm.style.left = x(total); p.append(dm);

  // oś
  const ax = el("div", "wf-axis"); ax.setAttribute("aria-hidden", "true");
  const ticks = el("div", "ticks");
  for (let t = lo; t <= hi + 1e-9; t += step) { const s = el("span", "tick", `${t}%`); s.style.left = x(t); ticks.append(s); }
  ax.append(el("div"), ticks, el("div"));
  root.append(ax);
}

/* ================= karta wyniku i szczegóły modelu ================= */

let lastAssessment = null;  // ostatni wynik pokazany na karcie
let record = null;   // zapisana ocena wczytana do formularza (po zapisie albo z historii)
// Poprawić można tylko ocenę, która nie jest anulowana i nie ma jeszcze poprawki.
const correctable = (rec) => rec && rec.status !== "entered-in-error" && !rec.superseded_by;
// Stan rozwinięcia sekcji szczegółów zapamiętywany jest na czas sesji przeglądarki,
// dlatego po przeliczeniu wyniku sekcja nie zwija się lekarzowi przy każdej zmianie pola.
const DETAILS_KEY = "strokeml.details";
const detailsState = () => { try { return JSON.parse(sessionStorage.getItem(DETAILS_KEY)) || {}; } catch { return {}; } };
function rememberDetails(name, open) {
  try { sessionStorage.setItem(DETAILS_KEY, JSON.stringify({ ...detailsState(), [name]: open })); } catch {}
}

/* Karta wyniku przed wypełnieniem formularza. */
function renderEmpty() {
  $("#result").innerHTML = `
    <div class="hero intro">
      <div class="k">Szacowane ryzyko udaru</div>
      <p class="empty-hint">Wynik pojawi się po uzupełnieniu danych pacjenta.</p>

      <button type="button" class="btn-secondary" id="load-example">Wczytaj przykładowego pacjenta</button>
    </div>`;
  $("#szczegoly").hidden = true;
}

/* Karta wyniku ma trzy poziomy szczegółowości. Pierwszy to ryzyko i porównanie z populacją referencyjną,
   drugi to trzy najważniejsze czynniki, a trzeci, domyślnie zwinięty, to wykres kaskadowy, tabela wartości
   i opis interpretacji. Lekarz widzi od razu najważniejsze informacje, a szczegóły rozwija tylko wtedy, gdy ich potrzebuje. */
function renderResult(a) {
  lastAssessment = a;
  const r = a.result, patient = a.patient;
  const { all, top, restSentence } = I.topFactors(r.contributions, patient, r.base_value);
  const risk = I.riskParts(r.probability);
  // Największy wpływ wśród pokazanych czynników wyznacza pełną długość małych pasków przy liście.
  const maxPP = Math.max(...top.map((f) => Math.abs(f.pp)), 1e-9);

  const card = $("#result");
  card.classList.remove("stale");
  announce(`Ryzyko ${risk.prefix} ${risk.value}, ${r.high_risk ? "powyżej" : "poniżej"} progu przesiewowego.`);
  card.innerHTML = `
    <span class="badge ${r.high_risk ? "" : "below"}">${r.high_risk ? "Powyżej" : "Poniżej"} progu przesiewowego (${fmtPct1(r.threshold)})</span>
    <div class="hero">
      <div class="k">Szacowane ryzyko udaru</div>
      <div class="v"><span class="approx">${risk.prefix}</span><span class="big num">${risk.value}</span><span class="missing">Uzupełnij lub popraw dane</span></div>
      <p>${I.comparisonSentence(r.probability, r.prevalence)}</p>
    </div>
    <div class="block">
      <div class="block-head">
        <h2 class="eyebrow">Co najbardziej wpływa na wynik</h2>
        <button type="button" class="link small" id="open-details" aria-controls="details">Szczegóły modelu ↓</button>
      </div>
      <ul class="factors">${top.map((f) => `
        <li>${TRIANGLE(f.direction)}
          <div><span class="name">${esc(f.label)}</span> <span class="val">${esc(f.shown)}</span></div>
          <div class="minibar" aria-hidden="true"><span class="${f.direction}" style="width:${(Math.abs(f.pp) / maxPP) * 100}%"></span></div>
          <div class="pp num">${f.amount}</div>
        </li>`).join("")}
      </ul>
      ${restSentence ? `<p class="note">${esc(restSentence)}</p>` : ""}
    </div>
    ${a.id ? recordStrip(a) : ""}`;

  const open = detailsState().model === true;  // trzeci poziom karty: domyślnie zwinięty, rozwijany na żądanie
  const det = $("#szczegoly");
  det.hidden = false;
  det.classList.remove("stale");
  det.innerHTML = `
    <details ${open ? "open" : ""} id="details">
      <summary>${CHEV(16)}Szczegóły modelu</summary>
      <div class="details-body">
        <div>
          <div class="chart-head">
            <div>
              <h3>Wpływ czynników na ryzyko</h3>
              <p>Od punktu wyjścia modelu do wyniku pacjenta; wartości w punktach procentowych (pp).</p>
            </div>
            <div class="legend" aria-hidden="true">
              <span><i class="sw" style="background:var(--up)"></i>podnosi ryzyko</span>
              <span><i class="sw" style="background:var(--down)"></i>obniża ryzyko</span>
              <span><i class="sw-thr"></i>próg przesiewowy ${fmtPct1(r.threshold)}</span>
            </div>
          </div>
          <div class="wf" id="wf" role="img" aria-labelledby="wf-desc"></div>
          <details class="sub" id="table-details" ${detailsState().table ? "open" : ""} style="margin-top:16px">
            <summary>Tabela wartości</summary>
            <table>
              <thead><tr><th>Czynnik</th><th>Wartość</th><th class="r">Wpływ</th></tr></thead>
              <tbody>
                <tr><td>Punkt wyjścia modelu</td><td></td><td class="r">${fmt(sigmoid(r.base_value) * 100)}%</td></tr>
                ${all.map((f) => `<tr><td>${esc(f.label)}</td><td>${esc(f.shown)}</td><td class="r">${f.amount}</td></tr>`).join("")}
              </tbody>
              <tfoot><tr><td colspan="2">Ryzyko pacjenta</td><td class="r">${fmt(r.probability * 100)}%</td></tr></tfoot>
            </table>
          </details>
        </div>
        <div>
          <h3>Jak interpretować ten wynik</h3>
          <p class="prose">Wynik to skalibrowany odsetek udarów wśród pacjentów o podobnych cechach w danych treningowych.
            Dane nie określają horyzontu czasowego, więc nie jest to ryzyko w ciągu roku ani 10 lat. Próg przesiewowy dobrano tak,
            by model wychwytywał co najmniej 80% pacjentów, u których w danych wystąpił udar, dlatego wynik powyżej progu
            oznacza wskazanie do dalszej oceny, a nie rozpoznanie.
            Wpływ czynników wyznaczono metodą SHAP: opisuje on działanie modelu, a nie przyczyny choroby.</p>
        </div>
        <p class="disclaimer">Narzędzie wspomagające. Nie zastępuje oceny klinicznej.
          <span class="versions">Model: ${esc(a.model_version || CFG?.versions?.model || "")} · aplikacja ${esc(a.app_version || CFG?.versions?.app || "")}</span></p>
      </div>
    </details>`;

  $("#details").addEventListener("toggle", (e) => {
    rememberDetails("model", e.target.open);
    if (e.target.open) renderWaterfall($("#wf"), r, all);
  });
  $("#table-details").addEventListener("toggle", (e) => rememberDetails("table", e.target.open));
  renderWaterfall($("#wf"), r, all);
}

/* Zapisana ocena: data, status i dostępne działania. Zapisanych ocen nie zmienia się w bazie.
   Poprawka tworzy nowy rekord powiązany z poprzednim, a anulowanie tylko zmienia status. Dzięki temu
   historia pokazuje, co lekarz widział w chwili oceny. */
const CANCEL_REASONS = ["Ocena zapisana dla niewłaściwego pacjenta", "Ocena zapisana przez pomyłkę"];

function recordStrip(a) {
  const flags = [];
  if (a.status === "entered-in-error") flags.push(`Ocena anulowana. Powód: ${esc(a.status_reason || "nie podano")}.`);
  if (a.superseded_by) flags.push(`Ta ocena została poprawiona. <button type="button" class="link" data-open="${esc(a.superseded_by)}">Otwórz poprawkę</button>`);
  if (a.supersedes_id) flags.push(`Poprawka wcześniejszej oceny. <button type="button" class="link" data-open="${esc(a.supersedes_id)}">Otwórz poprzednią</button>`);
  return `
    <div class="record">
      <p class="rec-meta">Zapisano ${esc(fmtDate(a.created_at))}${a.patient_ref ? ` · ${esc(a.patient_ref)}` : ""}</p>
      ${flags.map((f) => `<p class="rec-flag ${a.status === "entered-in-error" ? "err" : ""}">${f}</p>`).join("")}
      <div class="rec-actions">
        <a class="link" href="/api/assessments/${encodeURIComponent(a.id)}/fhir" download>Eksport FHIR</a>
        ${a.status !== "entered-in-error" ? '<button type="button" class="link" id="rec-cancel" aria-expanded="false" aria-controls="cancel-box">Anuluj ocenę</button>' : ""}
        <button type="button" class="link" id="rec-new">Nowa ocena</button>
      </div>
      ${a.status !== "entered-in-error" ? `
      <fieldset class="cancel-box" id="cancel-box" hidden>
        <legend>Powód anulowania</legend>
        ${CANCEL_REASONS.map((r, i) => `<label class="opt"><input type="radio" name="cancel_reason" value="${i}"> ${esc(r)}</label>`).join("")}
        <label class="opt"><input type="radio" name="cancel_reason" value="other"> Inny powód</label>
        <div class="field" id="cancel-other-field" hidden><input type="text" id="cancel-other" maxlength="200" aria-label="Inny powód anulowania"></div>
        <p class="note">Ocena zostanie w historii z oznaczeniem „anulowana”.</p>
        <p class="field-msg error" id="cancel-msg" role="alert"></p>
        <div class="cancel-actions">
          <button type="button" class="btn-secondary danger" id="cancel-confirm">Anuluj ocenę</button>
          <button type="button" class="link" id="cancel-back">Wróć</button>
        </div>
      </fieldset>` : ""}
    </div>`;
}

/* Czytnik ekranu ogłasza tylko krótki komunikat o wyniku, a nie całą kartę. Wynik przelicza się na bieżąco,
   więc odczytywanie całej karty po każdej zmianie pola byłoby uciążliwe. */
function announce(text) {
  const el = $("#result-announce");
  if (el.textContent !== text) el.textContent = text;
}

/* Gdy formularz przestaje być kompletny, liczba ryzyka zostaje zastąpiona napisem „Uzupełnij lub popraw dane”,
   a reszta karty i szczegóły modelu są ukryte (styles.css, klasa stale). Lekarz nie widzi wyniku,
   który nie odpowiada już wpisanym danym. */
function setStale(stale) {
  if (stale) announce("Wynik nieaktualny – uzupełnij lub popraw dane.");
  $("#result").classList.toggle("stale", stale);
  $("#szczegoly").classList.toggle("stale", stale);
}

/* ================= formularz ================= */
/* Formularz zbiera dane tak, jak wpisuje je lekarz (jednostki, BMI albo wzrost i masa ciała).
   Zamiana na wejście modelu odbywa się w backendzie (app/backend/form.py), testy: tests/test_form_mapping.py. */

const form = $("#patient-form");
const submitBtn = $("#submit-btn");
let CFG = null;                 // granice pól z /api/form-config, pobierane z backendu, żeby nie powtarzać ich w dwóch miejscach
const touched = new Set();      // pola, które lekarz już opuścił. Komunikat o błędzie pojawia się dopiero po opuszczeniu pola.

// Liczba wpisana przez lekarza. Przecinek i kropka są traktowane tak samo, spacje są pomijane.
// Puste pole daje null, a tekst, który nie jest liczbą, daje NaN.
const parseNum = (v) => {
  const t = String(v ?? "").trim().replace(/\s/g, "").replace(",", ".");
  if (!t) return null;
  return /^\d+(\.\d+)?$/.test(t) ? Number(t) : NaN;
};
const fmtR = (x, d = 1) => x.toLocaleString("pl-PL", { maximumFractionDigits: d });
const radio = (name) => form.querySelector(`input[name="${name}"]:checked`)?.value ?? null;
const glucoseUnit = () => radio("glucose_unit");
const bmiDirect = () => $("#bmi-direct").getAttribute("aria-pressed") === "true";
/* Przełączenie między wpisaniem BMI a wpisaniem wzrostu i masy ciała. Przełącznik to link pod pomiarami.
   Lekarz często zna wzrost i masę ciała, a nie samo BMI, dlatego ten wariant jest domyślny. */
function setBmiDirect(direct) {
  const t = $("#bmi-direct");
  t.setAttribute("aria-pressed", direct);
  t.textContent = direct ? "Oblicz BMI ze wzrostu i masy ciała" : "Wpisz BMI ręcznie";
  $("#measured-fields").hidden = direct;
  $("#direct-field").hidden = !direct;
  if (direct) { showMsg("height_cm", "ok", ""); showMsg("weight_kg", "ok", ""); } else showMsg("bmi", "ok", "");
}

// Opis pól formularza. RADIOS to pola wyboru jednej opcji, NUMBERS to pola liczbowe.
// hard to granice wartości możliwych, a train to zakres wartości w danych treningowych.
// Wartość poza hard jest błędem. Wartość poza train jest dopuszczalna, ale wynik jest mniej wiarygodny.
const RADIOS = { gender: "płeć", hypertension: "nadciśnienie tętnicze", heart_disease: "choroba serca", smoking_status: "palenie tytoniu" };
const NUMBERS = {
  age: { label: "wiek", unit: "lat", hard: () => CFG.hard.age, train: () => CFG.training.age },
  height_cm: { label: "wzrost", unit: "cm", hard: () => CFG.hard.height_cm },
  weight_kg: { label: "masa ciała", unit: "kg", hard: () => CFG.hard.weight_kg },
  bmi: { label: "BMI", unit: "kg/m²", hard: () => CFG.hard.bmi, train: () => CFG.training.bmi },
  glucose: {
    label: "glukoza", unit: () => (glucoseUnit() === "mmol/L" ? "mmol/l" : "mg/dl"),
    hard: () => (glucoseUnit() === "mmol/L" ? CFG.hard.glucose_mmoll : CFG.hard.glucose_mgdl),
    train: () => {
      const r = CFG.training.avg_glucose_level, k = glucoseUnit() === "mmol/L" ? CFG.mgdl_per_mmoll : 1;
      return { min: r.min / k, max: r.max / k };
    },
  },
};
const unitOf = (spec) => (typeof spec.unit === "function" ? spec.unit() : spec.unit);

/* ---- walidacja pojedynczego pola ----
   Wynik ma jeden z czterech stanów: empty (puste), error (wartość niemożliwa), warn (poza danymi treningowymi), ok. */
function checkNumber(name) {
  const spec = NUMBERS[name], value = parseNum(form.elements[name].value);
  const [lo, hi] = spec.hard();
  const range = `Podaj wartość od ${fmtR(lo)} do ${fmtR(hi)} ${unitOf(spec)}.`;
  if (value === null) return { value, state: "empty", msg: range };
  if (Number.isNaN(value) || value < lo || value > hi) return { value, state: "error", msg: range };
  const t = spec.train?.();
  if (t && (value < t.min || value > t.max))
    return { value, state: "warn", msg: `Poza zakresem danych, na których uczono model (${fmtR(t.min)}–${fmtR(t.max)} ${unitOf(spec)}) – wynik mniej wiarygodny.` };
  return { value, state: "ok", msg: "" };
}

/* BMI = masa ciała [kg] / wzrost [m]², zaokrąglone do jednego miejsca po przecinku. */
function computedBmi() {
  const h = checkNumber("height_cm"), w = checkNumber("weight_kg");
  if (h.state === "empty" || w.state === "empty" || h.state === "error" || w.state === "error") return null;
  return Math.round((w.value / (h.value / 100) ** 2) * 10) / 10;
}

/* Komunikat pojawia się po opuszczeniu pola. W trakcie pisania może tylko zniknąć, gdy wartość zostanie poprawiona.
   Błąd pokazywany przy każdym wpisanym znaku (np. „1” jako wiek przed wpisaniem „17”) byłby mylący. */
function showMsg(name, state, msg) {
  const box = $(`[data-field="${name}"]`, form), el = $(`#msg-${name}`);
  const editing = document.activeElement?.name === name && document.activeElement.type !== "radio";
  if (editing && (state === "error" || state === "warn") && !box.classList.contains(state)) return;
  box.classList.toggle("error", state === "error");
  box.classList.toggle("warn", state === "warn");
  el.className = `field-msg ${state === "error" ? "error" : state === "warn" ? "warn" : ""}`;
  el.textContent = state === "error" || state === "warn" ? msg : "";
  const input = form.elements[name];
  if (input && input.setAttribute) input.setAttribute("aria-invalid", state === "error");
}

/* ---- stan całego formularza ----
   collect() zbiera wszystkie pola, wypisuje braki i błędy oraz buduje obiekt patient wysyłany do backendu. */
function collect() {
  const missing = [], errors = [], fields = {};
  // kolejność jak na ekranie - lista braków na przycisku czyta się od góry formularza
  const order = ["gender", "age", ...(bmiDirect() ? ["bmi"] : ["height_cm", "weight_kg"]),
                 "hypertension", "heart_disease", "smoking_status", "glucose"];
  for (const name of order) {
    if (name in RADIOS) {
      fields[name] = radio(name);
      if (fields[name] === null) missing.push({ name, label: RADIOS[name] });
      continue;
    }
    const c = checkNumber(name);
    fields[name] = c;
    if (c.state === "empty") missing.push({ name, label: NUMBERS[name].label });
    if (c.state === "error") errors.push({ name, label: NUMBERS[name].label });
  }
  const bmi = bmiDirect() ? fields.bmi.value : computedBmi();
  if (!bmiDirect() && bmi !== null) {
    const [lo, hi] = CFG.hard.bmi;
    if (bmi < lo || bmi > hi) errors.push({ name: "height_cm", label: "wzrost lub masa ciała" });
  }
  const patient = {
    gender: fields.gender,
    age: fields.age.value,
    hypertension: fields.hypertension === "true",
    heart_disease: fields.heart_disease === "true",
    smoking_status: fields.smoking_status,
    glucose: fields.glucose.value,
    glucose_unit: glucoseUnit(),
    bmi_mode: bmiDirect() ? "direct" : "measured",
    height_cm: bmiDirect() ? null : fields.height_cm.value,
    weight_kg: bmiDirect() ? null : fields.weight_kg.value,
    bmi: bmiDirect() ? fields.bmi.value : null,
  };
  return { missing, errors, fields, bmi, patient, label: form.elements.patient_ref.value.trim() || null };
}

/* Wyliczone BMI pokazane pod wzrostem i masą ciała, z ostrzeżeniem, gdy wartość jest niemożliwa lub nietypowa. */
function renderBmiReadout(state) {
  const out = $("#bmi-readout"), val = $("#bmi-value");
  const show = !bmiDirect() && state.bmi !== null;
  val.textContent = show ? fmtR(state.bmi) : "—";
  out.className = "field-msg"; out.textContent = "";
  if (show) {
    const [lo, hi] = CFG.hard.bmi, t = CFG.training.bmi;
    if (state.bmi < lo || state.bmi > hi) { out.className = "field-msg error"; out.textContent = `Sprawdź wzrost i masę ciała – BMI poza zakresem ${lo}–${hi}.`; }
    else if (state.bmi < t.min || state.bmi > t.max) { out.className = "field-msg warn"; out.textContent = "BMI poza zakresem danych, na których uczono model – wynik mniej wiarygodny."; }
  }
  out.hidden = !out.textContent;
}

/* formy opcji palenia zależne od płci */
function inflectSmoking() {
  const g = radio("gender");
  $$("[data-smoking]", form).forEach((s) => (s.textContent = I.smokingLabel(s.dataset.smoking, g)));
}

// Lista pól na przycisku, np. „Uzupełnij: wiek, glukoza”. Przy więcej niż trzech polach reszta jest podana liczbą.
const listLabels = (items) => {
  const names = [...new Set(items.map((i) => i.label))];
  return names.length > 3 ? `${names.slice(0, 3).join(", ")} i ${names.length - 3} więcej` : names.join(", ");
};

// Sygnatura to tekstowy zapis danych pacjenta. Porównanie sygnatur pokazuje, czy dane zmieniły się od ostatniego
// zapisu (savedSig) albo od ostatniego przeliczenia (previewSig). Bez zmian nie ma potrzeby wysyłać zapytania.
let savedSig = null, previewSig = null, previewTimer = null, previewSeq = 0;

/* Główna funkcja formularza, wywoływana po każdej zmianie. Pokazuje komunikaty przy polach,
   ustawia tekst przycisku zapisu i, gdy dane są kompletne, zleca przeliczenie wyniku. */
function update() {
  if (!CFG) return;
  const state = collect();
  for (const name of touched) {
    if (name in NUMBERS && state.fields[name]) showMsg(name, state.fields[name].state === "empty" ? "error" : state.fields[name].state, state.fields[name].msg);
    if (name in RADIOS) showMsg(name, state.fields[name] === null ? "error" : "ok", `Wybierz: ${RADIOS[name]}.`);
  }
  renderBmiReadout(state);
  inflectSmoking();

  const complete = !state.missing.length && !state.errors.length;
  const sig = JSON.stringify(state.patient);
  submitBtn.classList.toggle("incomplete", !complete);
  submitBtn.classList.toggle("saved", complete && sig + state.label === savedSig);
  // Przycisk mówi, czego brakuje, zamiast być nieaktywnym. Lekarz nie musi szukać, dlaczego nie może zapisać oceny.
  submitBtn.textContent = state.errors.length ? `Popraw: ${listLabels(state.errors)}`
    : state.missing.length ? `Uzupełnij: ${listLabels(state.missing)}`
    : sig + state.label === savedSig ? "Zapisano w historii"
    : correctable(record) ? "Zapisz poprawkę oceny" : "Zapisz ocenę w historii";

  if (lastAssessment) setStale(!complete);
  if (complete && sig !== previewSig) schedulePreview(state, sig);
  return state;
}

/* ---- wynik na żywo (bez zapisu) ----
   Zapytanie wysyłane jest 300 ms po ostatniej zmianie, a nie przy każdym znaku. Przy szybkim pisaniu
   backend dostaje jedno zapytanie zamiast kilku. Numer seq pozwala odrzucić odpowiedź, która przyszła
   później niż odpowiedź na nowsze dane. */
function schedulePreview(state, sig) {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(async () => {
    const seq = ++previewSeq;
    try {
      const res = await api("/api/predict", { method: "POST", body: JSON.stringify(state.patient) });
      if (seq !== previewSeq) return;  // w międzyczasie przyszła nowsza zmiana
      previewSig = sig;
      $("#form-error").hidden = true;
      renderResult(res);
      update();
    } catch (ex) {
      $("#form-error").textContent = `Nie udało się policzyć wyniku: ${ex.message}`;
      $("#form-error").hidden = false;
    }
  }, 300);
}

/* ---- zapis do historii ----
   Zapis wysyła dane pacjenta, a nie gotowy wynik. Backend liczy wynik ponownie, więc w bazie trafia
   zawsze wynik obliczony przez model, a nie wartość przesłana z przeglądarki. */
const ALL_FIELDS = [...Object.keys(RADIOS), "age", "glucose", "height_cm", "weight_kg", "bmi"];
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  ALL_FIELDS.forEach((n) => touched.add(n));
  const state = update();
  const first = state.errors[0] || state.missing[0];
  if (first) {  // przycisk mówi, czego brakuje, a kliknięcie prowadzi do pierwszego takiego pola
    const el = form.querySelector(`input[name="${first.name}"]:checked`) || form.querySelector(`input[name="${first.name}"]`);
    el?.focus();
    return;
  }
  const sig = JSON.stringify(state.patient) + state.label;
  if (sig === savedSig) return;
  submitBtn.setAttribute("aria-busy", "true");
  try {
    const body = { patient_ref: state.label, patient: state.patient, supersedes_id: correctable(record) ? record.id : null };
    const saved = await api("/api/assessments", { method: "POST", body: JSON.stringify(body) });
    record = saved;
    savedSig = sig;
    previewSig = JSON.stringify(state.patient);
    renderResult(saved);
    $("#form-error").hidden = true;
  } catch (ex) {
    $("#form-error").textContent = `Nie udało się zapisać oceny: ${ex.message}`;
    $("#form-error").hidden = false;
  } finally {
    submitBtn.removeAttribute("aria-busy");
    update();
  }
});

/* Safari domyślnie pomija w kolejności Tab pola wyboru i przyciski (zatrzymuje się tylko na polach tekstowych),
   chyba że element ma jawny tabindex. Dlatego: w każdej grupie opcji tabindex="0" ma opcja zaznaczona
   (albo pierwsza, gdy nic nie wybrano), pozostałe -1 – tak samo jak natywnie w Chrome i Firefoksie. */
function syncTabStops() {
  const groups = new Set($$('input[type="radio"]', form).map((i) => i.name));
  for (const name of groups) {
    // każda opcja osiągalna Tabem (obsługa Taba w grupie niżej); -1 blokowałoby Shift+Tab, który wchodzi do grupy od końca
    $$(`input[name="${name}"]`, form).forEach((r) => (r.tabIndex = 0));
  }
  $$('input[type="checkbox"], button', form).forEach((el) => (el.tabIndex = 0));
  submitBtn.tabIndex = 0;  // przycisk zapisu jest w karcie wyniku, poza elementem form
}
form.addEventListener("change", syncTabStops);
form.addEventListener("reset", () => setTimeout(syncTabStops));

/* klawiatura w opcjach: Enter zaznacza opcję i przechodzi do następnego pola (jak Tab), Spacja i strzałki działają natywnie */
const focusables = () => $$("input, button, [tabindex]:not([tabindex='-1'])", form)
  .filter((el) => !el.disabled && el.offsetParent !== null && (el.type !== "radio" || el.checked || !form.querySelector(`input[name="${el.name}"]:checked`) && el === form.querySelector(`input[name="${el.name}"]`)));
/* Tab w przełącznikach: przechodzi po kolejnych opcjach grupy (Nie → Tak), a z ostatniej do następnego pola.
   Natywnie Tab przeskakuje całą grupę i opcję zmienia się tylko strzałkami – strzałki nadal działają. */
const tabbables = () => $$("input, button", form).filter((el) => !el.disabled && el.tabIndex >= 0 && el.offsetParent !== null);
form.addEventListener("keydown", (e) => {
  if (e.key !== "Tab" || e.altKey || e.ctrlKey || e.metaKey) return;
  const list = tabbables(), next = list[list.indexOf(e.target) + (e.shiftKey ? -1 : 1)];
  // poza formularzem i między zwykłymi polami zostaje natywny Tab; przy opcjach przeglądarka skakałaby
  // od razu do zaznaczonej opcji (albo przez całą grupę), więc fokus przenosimy sami, opcja po opcji
  if (!next || (e.target.type !== "radio" && next.type !== "radio")) return;
  e.preventDefault();
  next.focus();
});

form.addEventListener("keydown", (e) => {
  if (e.key !== "Enter" || (e.target.type !== "radio" && e.target.type !== "checkbox")) return;
  e.preventDefault();
  if (e.target.type === "radio" && !e.target.checked) {
    e.target.checked = true;
    e.target.dispatchEvent(new Event("input", { bubbles: true }));
    e.target.dispatchEvent(new Event("change", { bubbles: true }));
  }
  const list = focusables(), i = list.indexOf(e.target);
  list.slice(i + 1).find((el) => el.name !== e.target.name)?.focus();
});

// Każda zmiana pola przelicza stan formularza. Zmiana jednostki glukozy ma osobną obsługę niżej.
form.addEventListener("input", (e) => {
  if (e.target.name === "glucose_unit") return;
  if (e.target.type === "radio") touched.add(e.target.name);
  update();
});
form.addEventListener("focusout", (e) => {
  const name = e.target.name;
  if (name in NUMBERS && e.target.value.trim() !== "") touched.add(name);
  setTimeout(update);  // po przejściu fokusu - pole nie jest już "w edycji"
});

/* Jednostka glukozy. Po zmianie jednostki wpisana wartość jest przeliczana, żeby nie zmienić jej znaczenia.
   Bez tego 100 mg/dl po przełączeniu stałoby się 100 mmol/l. */
let lastUnit = "mg/dL";
form.addEventListener("change", (e) => {
  if (e.target.name !== "glucose_unit") return;
  const unit = glucoseUnit(), input = form.elements.glucose, v = parseNum(input.value);
  if (v !== null && !Number.isNaN(v) && unit !== lastUnit) {
    const k = CFG.mgdl_per_mmoll;
    input.value = unit === "mmol/L" ? fmtR(v / k, 1) : fmtR(v * k, 0);
  }
  lastUnit = unit;
  update();
});

/* BMI wpisane ręcznie zamiast wzrostu i masy ciała */
$("#bmi-direct").addEventListener("click", () => {
  const direct = !bmiDirect();
  if (direct && !form.elements.bmi.value) {
    const b = computedBmi();
    if (b !== null) form.elements.bmi.value = fmtR(b);
  }
  setBmiDirect(direct);
  update();
  (direct ? form.elements.bmi : form.elements.height_cm).focus();
});
/* identyfikator jest w karcie wyniku (poza elementem form), więc jego zdarzenia nie docierają do formularza */
$("#f-label").addEventListener("input", update);

/* ---- wypełnianie formularza (przykład, ocena z historii) ----
   Formularz wypełniany jest wartościami w takiej postaci, w jakiej wpisał je lekarz (np. glukoza w mmol/l). */
function formHasData() {
  return [...form.elements].some((i) => i.type === "text" && i.value.trim())
    || Object.keys(RADIOS).some((n) => radio(n) !== null);
}

function fillForm(p, label = "") {
  form.reset();
  touched.clear();
  const setRadio = (name, value) => { const el = form.querySelector(`input[name="${name}"][value="${value}"]`); if (el) el.checked = true; };
  setRadio("gender", p.gender);
  setRadio("hypertension", String(!!p.hypertension));
  setRadio("heart_disease", String(!!p.heart_disease));
  setRadio("smoking_status", p.smoking_status);
  const g = p.glucose_entered || { value: p.avg_glucose_level, unit: "mg/dL" };
  setRadio("glucose_unit", g.unit);
  lastUnit = g.unit;
  form.elements.glucose.value = fmtR(g.value, 2);
  form.elements.age.value = fmtR(p.age, 2);
  const direct = p.bmi_mode === "direct" || !p.height_cm;
  setBmiDirect(direct);
  if (direct) form.elements.bmi.value = fmtR(p.bmi);
  else { form.elements.height_cm.value = fmtR(p.height_cm); form.elements.weight_kg.value = fmtR(p.weight_kg); }
  form.elements.patient_ref.value = label || "";
  ALL_FIELDS.forEach((n) => touched.add(n));
  syncTabStops();
}

// Przykładowy pacjent do szybkiego sprawdzenia działania kalkulatora.
const EXAMPLE = { gender: "Male", age: 67, hypertension: false, heart_disease: true, smoking_status: "formerly smoked",
  glucose_entered: { value: 229, unit: "mg/dL" }, bmi_mode: "measured", height_cm: 175, weight_kg: 112 };

document.addEventListener("click", (e) => {
  if (e.target.id !== "load-example") return;
  if (formHasData() && !confirm("Formularz zawiera już dane. Zastąpić je przykładowym pacjentem?")) return;
  newAssessment();
  fillForm(EXAMPLE);
  update();
  form.elements.age.focus();
});

/* Działania na zapisanej ocenie: nowa ocena, anulowanie z podaniem powodu i otwarcie powiązanej oceny. */
function newAssessment() {
  record = null; lastAssessment = null; savedSig = null; previewSig = null;
  form.reset();
  touched.clear();
  ALL_FIELDS.forEach((n) => showMsg(n, "ok", ""));
  setBmiDirect(false);
  renderEmpty();
  syncTabStops();
  update();
}

document.addEventListener("change", (e) => {
  if (e.target.name !== "cancel_reason") return;
  $("#cancel-other-field").hidden = e.target.value !== "other";
  $("#cancel-msg").textContent = "";
  if (e.target.value === "other") $("#cancel-other").focus();
});

document.addEventListener("click", async (e) => {
  const t = e.target.closest("button");
  if (!t) return;
  if (t.id === "open-details") {  // link w karcie wyniku: rozwija szczegóły i przewija do nich
    const det = $("#details");
    if (!det) return;
    det.open = true;
    const smooth = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    $("#szczegoly").scrollIntoView({ behavior: smooth ? "smooth" : "auto", block: "start" });
    det.querySelector("summary").focus({ preventScroll: true });
  } else if (t.id === "rec-new") {
    newAssessment();
    form.querySelector('input[name="gender"]').focus();
  } else if (t.id === "rec-cancel" || t.id === "cancel-back") {
    const box = $("#cancel-box"), opening = box.hidden;
    box.hidden = !opening;
    $("#rec-cancel").setAttribute("aria-expanded", opening);
    (opening ? box.querySelector("input") : $("#rec-cancel")).focus();
  } else if (t.id === "cancel-confirm") {
    const choice = document.querySelector('input[name="cancel_reason"]:checked')?.value;
    const reason = choice === "other" ? $("#cancel-other").value.trim() : CANCEL_REASONS[choice];
    if (!reason) {
      $("#cancel-msg").textContent = choice === "other" ? "Wpisz powód anulowania." : "Wybierz powód anulowania.";
      return;
    }
    try {
      record = await api(`/api/assessments/${record.id}/cancel`, { method: "POST", body: JSON.stringify({ reason }) });
      renderResult(record);
      update();
      $("#rec-new")?.focus();
    } catch (ex) { $("#cancel-msg").textContent = `Nie udało się anulować oceny: ${ex.message}`; }
  } else if (t.dataset.open) {
    openRecord(t.dataset.open);
  }
});

/* Otwarcie oceny z historii. Karta pokazuje wynik zapisany w bazie, a nie przeliczony na nowo.
   Gdyby model został zmieniony, lekarz nadal widzi wynik, na którego podstawie podjął decyzję. */
async function openRecord(id) {
  const a = await api(`/api/assessments/${encodeURIComponent(id)}`);
  if (location.hash !== "#ocena") location.hash = "#ocena";
  fillForm(a.patient, a.patient_ref);
  const state = collect();
  record = a;
  savedSig = JSON.stringify(state.patient) + state.label;
  previewSig = JSON.stringify(state.patient);
  renderResult(a);   // wynik zapisany w bazie, nie przeliczony na nowo
  update();
}

/* Start formularza: pobranie granic pól z backendu. */
async function initForm() {
  syncTabStops();
  CFG = await api("/api/form-config");
  update();
}

/* ================= historia ================= */

/* Tabela zapisanych ocen, od najnowszej. Wiersz można otworzyć kliknięciem albo klawiszem Enter.
   Ocena anulowana i ocena zastąpiona poprawką są wyróżnione, ale nadal widoczne. */
async function loadHistory() {
  const tbody = $("#history-table tbody");
  const rows = await api("/api/assessments");
  $("#history-empty").hidden = rows.length > 0;
  $(".table-scroll").hidden = rows.length === 0;
  const status = (r) => r.status === "entered-in-error" ? "anulowana"
    : r.superseded ? "poprawiona" : r.status === "amended" ? "poprawka" : "aktualna";
  tbody.innerHTML = rows.map((r) => `
    <tr data-id="${r.id}" tabindex="0" class="${r.status === "entered-in-error" ? "void" : r.superseded ? "old" : ""}">
      <td>${fmtDate(r.created_at)}</td>
      <td>${esc(r.patient_ref) || '<span class="muted">—</span>'}</td>
      <td>${r.gender === "Male" ? '<span aria-hidden="true">M</span><span class="sr-only">mężczyzna</span>' : '<span aria-hidden="true">K</span><span class="sr-only">kobieta</span>'}</td>
      <td class="r">${Math.round(r.age)}</td>
      <td class="r">${I.riskParts(r.probability).value}</td>
      <td><span class="pill ${r.high_risk ? "above" : "below"}">${r.high_risk ? "powyżej" : "poniżej"}</span></td>
      <td>${esc(r.top_factor)} <span class="muted">${esc(r.top_factor === "Wiek" ? I.ageText(r.age) : String(r.top_factor_value).split(" · ")[0])}</span></td>
      <td class="status">${status(r)}</td>
    </tr>`).join("");
  $$("tr[data-id]", tbody).forEach((tr) => {
    tr.addEventListener("click", () => openRecord(tr.dataset.id));
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter") openRecord(tr.dataset.id); });
  });
}

// Po zmianie rozmiaru okna wykres jest rysowany na nowo, bo podziałka osi zależy od szerokości.
// Opóźnienie 120 ms sprawia, że wykres nie jest rysowany wiele razy podczas przeciągania krawędzi okna.
let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (lastAssessment && $("#details")?.open) {
      const r = lastAssessment.result;
      renderWaterfall($("#wf"), r, I.topFactors(r.contributions, lastAssessment.patient, r.base_value).all);
    }
  }, 120);
});

/* ================= powrót na górę ================= */
/* przycisk pojawia się po przewinięciu strony; po kliknięciu fokus wraca do nagłówka widoku */
const toTop = $("#to-top");
const syncToTop = () => (toTop.hidden = window.scrollY < 400);
window.addEventListener("scroll", syncToTop, { passive: true });
toTop.addEventListener("click", () => {
  const smooth = !matchMedia("(prefers-reduced-motion: reduce)").matches;
  window.scrollTo({ top: 0, behavior: smooth ? "smooth" : "auto" });
  const h = $(".view:not([hidden]) h1");
  if (h) { h.tabIndex = -1; h.focus({ preventScroll: true }); }
});

// Uruchomienie aplikacji: pusta karta wyniku, wybór widoku i pobranie konfiguracji formularza.
renderEmpty();
route();
initForm();
