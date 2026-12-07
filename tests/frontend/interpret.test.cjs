// Testy interpretacji wyniku (app/frontend/interpret.js). Uruchomienie: node --test tests/frontend/*.test.cjs
const test = require("node:test");
const assert = require("node:assert/strict");
const I = require("../../app/frontend/interpret.js");

const PATIENT = { gender: "Male", age: 67, hypertension: false, heart_disease: true,
  avg_glucose_level: 229, bmi: 36.6, smoking_status: "formerly smoked" };
const c = (feature, shap, label = feature, value = "") => ({ feature, label, value, shap });
const BASE = -2.8765;  // punkt wyjścia modelu (log-odds), ok. 5,3%
const sig = (z) => 1 / (1 + Math.exp(-z));

test("wynik w karcie: liczba całkowita, poniżej 1% słownie", () => {
  assert.deepEqual(I.riskParts(0.124), { prefix: "ok.", value: "12%" });
  assert.deepEqual(I.riskParts(0.125), { prefix: "ok.", value: "13%" });
  assert.deepEqual(I.riskParts(0.0643), { prefix: "ok.", value: "6%" });
  assert.deepEqual(I.riskParts(0.01), { prefix: "ok.", value: "1%" });
  assert.deepEqual(I.riskParts(0.0099), { prefix: "poniżej", value: "1%" });
});

test("porównanie z populacją referencyjną: krotność z odmianą, podobne w 0,8–1,25", () => {
  const ref = 0.049;
  assert.equal(I.comparisonSentence(0.124, ref), "2,5 raza wyższe niż w populacji referencyjnej (4,9%).");
  assert.equal(I.comparisonSentence(0.147, ref), "3 razy wyższe niż w populacji referencyjnej (4,9%).");
  assert.equal(I.comparisonSentence(0.0539, ref), "Podobne jak w populacji referencyjnej (4,9%).");
  assert.equal(I.comparisonSentence(0.0392, ref), "Podobne jak w populacji referencyjnej (4,9%).");
  assert.equal(I.comparisonSentence(0.0245, ref), "2 razy niższe niż w populacji referencyjnej (4,9%).");
  assert.equal(I.comparisonSentence(0.001, ref), "Ponad 10 razy niższe niż w populacji referencyjnej (4,9%).");
});

test("punkty procentowe: znak i jedno miejsce po przecinku", () => {
  assert.equal(I.fmtPP(3.46), "+3,5 pp");
  assert.equal(I.fmtPP(3), "+3,0 pp");
  assert.equal(I.fmtPP(-0.66), "−0,7 pp");
  assert.equal(I.fmtPP(0.01), "0,0 pp");
  assert.equal(I.fmtPP(-0.04), "0,0 pp");
});

test("palenie: formy zależne od płci", () => {
  assert.equal(I.smokingLabel("never smoked", "Female"), "Nigdy nie paliła");
  assert.equal(I.smokingLabel("never smoked", "Male"), "Nigdy nie palił");
  assert.equal(I.smokingLabel("never smoked", null), "Nigdy nie palił(a)");
  assert.equal(I.smokingLabel("formerly smoked", "Female"), "Paliła w przeszłości");
  assert.equal(I.smokingLabel("formerly smoked", "Male"), "Palił w przeszłości");
  assert.equal(I.smokingLabel("smokes", "Female"), "Pali obecnie");
  assert.equal(I.smokingLabel("Unknown", "Male"), "Brak danych");
});

test("przykładowy pacjent: 3 czynniki o największym |SHAP|, reszta wymieniona osobno, pp sumują się do wyniku", () => {
  const contribs = [c("age", 0.483, "Wiek", "67 lat"), c("avg_glucose_level", 0.436, "Glukoza na czczo", "229 mg/dl"),
    c("heart_disease", 0.108, "Choroba serca", "tak"), c("hypertension", -0.068, "Nadciśnienie tętnicze", "nie"),
    c("bmi", -0.042, "BMI", "36,6 kg/m² · 175 cm, 112 kg"), c("smoking_status", 0.009, "Palenie", "palił(a) w przeszłości"),
    c("gender", -0.003, "Płeć", "mężczyzna")];
  const out = I.topFactors(contribs, PATIENT, BASE);
  assert.deepEqual(out.top.map((f) => f.feature), ["age", "avg_glucose_level", "heart_disease"]);
  assert.deepEqual(out.top.map((f) => f.direction), ["up", "up", "up"]);
  assert.ok(out.top.every((f) => /^[+−]?\d+,\d pp$/.test(f.amount)));
  const pp = Object.fromEntries(out.all.map((f) => [f.feature, f.pp]));
  const amt = I.fmtImpact;
  assert.equal(out.restSentence,
    `Pozostałe czynniki mają mniejszy wpływ: nadciśnienie tętnicze ${amt(pp.hypertension)}, BMI ${amt(pp.bmi)}, ` +
    `palenie ${amt(pp.smoking_status)}, płeć ${amt(pp.gender)}.`);
  assert.ok(!/łącznie/.test(out.restSentence));
  const total = out.all.reduce((s, f) => s + f.pp, 0);
  const expected = (sig(BASE + contribs.reduce((s, x) => s + x.shap, 0)) - sig(BASE)) * 100;
  assert.ok(Math.abs(total - expected) < 1e-9);
  // wartości w wierszach: BMI bez wzrostu i masy, palenie w formie zależnej od płci
  const byF = Object.fromEntries(out.all.map((f) => [f.feature, f.shown]));
  assert.equal(byF.bmi, "36,6 kg/m²");
  assert.equal(byF.smoking_status, "palił w przeszłości");
});

test("kaskada: każdy czynnik zaczyna się tam, gdzie skończył poprzedni", () => {
  const all = I.withPP([c("age", 1.2), c("bmi", -0.3), c("gender", 0)], BASE);
  assert.ok(Math.abs(all[0].from - sig(BASE) * 100) < 1e-12);
  for (let i = 1; i < all.length; i++) assert.ok(Math.abs(all[i].from - all[i - 1].to) < 1e-12);
  assert.equal(all.at(-1).pp, 0);
});

test("kolejność wg |pp| jest taka sama jak wg |SHAP| (bez wierszy +3,0 nad +4,0)", () => {
  const all = I.withPP([c("age", 0.483), c("avg_glucose_level", 0.436), c("heart_disease", 0.108), c("hypertension", -0.068)], BASE);
  for (let i = 1; i < all.length; i++) assert.ok(Math.abs(all[i - 1].pp) >= Math.abs(all[i].pp));
});

test("wpływ bliski zera: „poniżej 0,1 pp” zamiast „0,0 pp”", () => {
  assert.equal(I.fmtImpact(0.04), "poniżej 0,1 pp");
  assert.equal(I.fmtImpact(-0.04), "poniżej 0,1 pp");
  assert.equal(I.fmtImpact(0.05), "+0,1 pp");
  assert.equal(I.fmtImpact(-0.3), "−0,3 pp");
});

test("wiek: odmiana lat/lata/rok i wiek ułamkowy", () => {
  const cases = { 1: "1 rok", 2: "2 lata", 4: "4 lata", 5: "5 lat", 12: "12 lat", 14: "14 lat", 22: "22 lata",
    34: "34 lata", 45: "45 lat", 63: "63 lata", 67: "67 lat", 72: "72 lata", 81: "81 lat", 104: "104 lata", 112: "112 lat" };
  for (const [age, text] of Object.entries(cases)) assert.equal(I.ageText(Number(age)), text);
  assert.equal(I.ageText(0.5), "0,5 roku");
  assert.equal(I.factorValue({ feature: "age", value: "63 lat" }, { age: 63 }), "63 lata");  // stare oceny w bazie
});
