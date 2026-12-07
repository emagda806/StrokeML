"""Eksport oceny do standardu FHIR R4.

FHIR (ang. Fast Healthcare Interoperability Resources) to standard wymiany danych medycznych
między systemami. Dane zapisuje się w nim jako zasoby (ang. resources) o ustalonej strukturze.
Funkcja bundle tworzy paczkę zasobów (Bundle typu transaction), którą można wysłać na serwer
FHIR w jednym żądaniu. Paczka zawiera następujące zasoby:

    Patient          pacjent: płeć i pseudonim jako identyfikator, bez danych identyfikujących,
    Observation      dane wejściowe z kodami LOINC: wiek, wzrost, masa ciała, BMI, glukoza na czczo i palenie,
    Condition        nadciśnienie (ICD-10 I10) i choroba serca (ICD-10 I51.9); brak choroby zapisano
                     jako verificationStatus "refuted", czyli wykluczona,
    RiskAssessment   wynik: prawdopodobieństwo udaru, model i jego wersja oraz odwołania do danych wejściowych.

W docelowym wdrożeniu (SMART on FHIR) dane pacjenta przekazuje system szpitalny,
a wynik oceny (RiskAssessment) wraca do tego systemu.
"""

import uuid
from datetime import datetime

# Adresy słowników kodów. Kod ma znaczenie tylko razem ze słownikiem, z którego pochodzi.
LOINC = "http://loinc.org"                  # badania i pomiary
SNOMED = "http://snomed.info/sct"           # pojęcia kliniczne, np. status palenia
ICD10 = "http://hl7.org/fhir/sid/icd-10"    # klasyfikacja chorób
UCUM = "http://unitsofmeasure.org"          # jednostki miar
# W systemie szpitalnym byłby tu identyfikator pacjenta z elektronicznej dokumentacji medycznej.
PATIENT_REF_SYSTEM = "urn:strokeml:patient-ref"
MODEL_SYSTEM = "urn:strokeml:model"

# Status palenia: kod LOINC 72166-2 ("Tobacco smoking status") z wartościami ze słownika SNOMED CT.
SMOKING = {
    "never smoked": ("266919005", "Never smoked tobacco"),
    "formerly smoked": ("8517006", "Ex-smoker"),
    "smokes": ("77176002", "Smoker"),
    "Unknown": ("266927001", "Tobacco smoking consumption unknown"),
}
# Kategorie obserwacji: parametry życiowe, badania laboratoryjne i wywiad społeczny.
CATEGORY_VITAL = {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category",
                              "code": "vital-signs", "display": "Vital Signs"}]}
CATEGORY_LAB = {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category",
                            "code": "laboratory", "display": "Laboratory"}]}
CATEGORY_SOCIAL = {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category",
                               "code": "social-history", "display": "Social History"}]}


def _urn() -> str:
    """Tymczasowy identyfikator zasobu w paczce. Serwer FHIR nadaje zasobom własne identyfikatory."""
    return f"urn:uuid:{uuid.uuid4()}"


def _iso(dt) -> str:
    """Data w formacie ISO 8601, wymaganym przez FHIR."""
    return dt.isoformat() if isinstance(dt, datetime) else str(dt)


def _quantity(value: float, unit: str, code: str) -> dict:
    """Wartość liczbowa z jednostką zapisaną w słowniku UCUM."""
    return {"value": round(float(value), 2), "unit": unit, "system": UCUM, "code": code}


def bundle(record: dict) -> dict:
    """Paczka FHIR dla jednej oceny zapisanej w bazie.

    record zawiera pola oceny z bazy: id, created_at, status, patient_ref, model_version,
    app_version, inputs i outputs.
    """
    # Dane wejściowe modelu oraz wzrost i masa ciała, jeśli zostały wpisane.
    p = record["inputs"]["patient"]
    res = record["outputs"]
    when = _iso(record["created_at"])
    patient_urn = _urn()
    subject = {"reference": patient_urn}
    # entries to zasoby paczki, a basis to odwołania do danych, na których oparto ocenę.
    entries, basis = [], []

    def add(resource: dict, to_basis: bool = True):
        """Dodaje zasób do paczki. request POST oznacza, że serwer ma go utworzyć."""
        url = _urn()
        entries.append({"fullUrl": url, "resource": resource,
                        "request": {"method": "POST", "url": resource["resourceType"]}})
        if to_basis:
            basis.append({"reference": url})
        return url

    # Pacjent. Identyfikator (pseudonim) jest dodawany tylko wtedy, gdy lekarz go wpisał.
    patient = {"resourceType": "Patient", "gender": {"Male": "male", "Female": "female"}[p["gender"]]}
    if record.get("patient_ref"):
        patient["identifier"] = [{"system": PATIENT_REF_SYSTEM, "value": record["patient_ref"]}]
    entries.append({"fullUrl": patient_urn, "resource": patient, "request": {"method": "POST", "url": "Patient"}})

    def observation(code: str, display: str, category: dict, value: dict) -> dict:
        """Obserwacja: kod LOINC, kategoria, pacjent, data i wartość."""
        return {"resourceType": "Observation", "status": "final", "category": [category],
                "code": {"coding": [{"system": LOINC, "code": code, "display": display}]},
                "subject": subject, "effectiveDateTime": when, **value}

    # Wzrost i masa ciała są eksportowane tylko wtedy, gdy BMI policzono na ich podstawie.
    add(observation("30525-0", "Age", CATEGORY_SOCIAL, {"valueQuantity": _quantity(p["age"], "a", "a")}))
    if p.get("height_cm"):
        add(observation("8302-2", "Body height", CATEGORY_VITAL, {"valueQuantity": _quantity(p["height_cm"], "cm", "cm")}))
    if p.get("weight_kg"):
        add(observation("29463-7", "Body weight", CATEGORY_VITAL, {"valueQuantity": _quantity(p["weight_kg"], "kg", "kg")}))
    add(observation("39156-5", "Body mass index (BMI) [Ratio]", CATEGORY_VITAL,
                    {"valueQuantity": _quantity(p["bmi"], "kg/m2", "kg/m2")}))
    add(observation("1558-6", "Fasting glucose [Mass/volume] in Serum or Plasma", CATEGORY_LAB,
                    {"valueQuantity": _quantity(p["avg_glucose_level"], "mg/dL", "mg/dL")}))
    code, display = SMOKING[p["smoking_status"]]
    add(observation("72166-2", "Tobacco smoking status", CATEGORY_SOCIAL,
                    {"valueCodeableConcept": {"coding": [{"system": SNOMED, "code": code, "display": display}]}}))

    def condition(icd: str, display: str, present: bool) -> dict:
        """Choroba z kodem ICD-10. Choroba obecna ma status potwierdzona i aktywna, a nieobecna wykluczona."""
        c = {"resourceType": "Condition", "subject": subject, "recordedDate": when,
             "code": {"coding": [{"system": ICD10, "code": icd, "display": display}]},
             "verificationStatus": {"coding": [{
                 "system": "http://terminology.hl7.org/CodeSystem/condition-ver-status",
                 "code": "confirmed" if present else "refuted"}]}}
        if present:
            c["clinicalStatus"] = {"coding": [{
                "system": "http://terminology.hl7.org/CodeSystem/condition-clinical", "code": "active"}]}
        return c

    add(condition("I10", "Essential (primary) hypertension", bool(p["hypertension"])))
    add(condition("I51.9", "Heart disease, unspecified", bool(p["heart_disease"])))

    # Wkłady cech (wartości SHAP) zapisano jako notatkę tekstową, ponieważ FHIR nie ma na nie osobnego pola.
    shap_note = "; ".join(f"{c['label']} ({c['value']}): SHAP {c['shap']:+.3f}" for c in res["contributions"])
    risk = {
        "resourceType": "RiskAssessment",
        "identifier": [{"system": "urn:strokeml:assessment", "value": record["id"]}],
        "status": record["status"],
        "subject": subject,
        "occurrenceDateTime": when,
        # Metoda oceny: model i jego wersja, dzięki czemu wiadomo, którym modelem policzono wynik.
        "method": {"coding": [{"system": MODEL_SYSTEM, "code": record["model_version"], "display": res.get("model")}],
                   "text": f"Kalkulator ryzyka udaru mózgu {record['app_version']}, model {record['model_version']}"},
        "basis": basis,
        # Przewidywanie: udar mózgu (kod SNOMED CT), prawdopodobieństwo i ocena względem progu przesiewowego.
        "prediction": [{
            "outcome": {"coding": [{"system": SNOMED, "code": "230690007", "display": "Cerebrovascular accident"}],
                        "text": "Udar mózgu"},
            "probabilityDecimal": round(res["probability"], 4),
            "qualitativeRisk": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/risk-probability",
                                            "code": "high" if res["high_risk"] else "low"}],
                                "text": ("Powyżej" if res["high_risk"] else "Poniżej") + f" progu przesiewowego {res['threshold']:.4f}"},
            "rationale": "Odsetek udarów u pacjentów o podobnych cechach w danych treningowych; bez horyzontu czasowego.",
        }],
        "note": [{"text": f"Wkład czynników (SHAP, skalibrowane log-odds, punkt wyjścia {res['base_value']:+.3f}): {shap_note}"}],
    }
    # Ocena anulowana. Zasób RiskAssessment w wersji R4 nie ma pola na powód, dlatego zapisano go w notatce.
    if record["status"] == "entered-in-error":
        risk["note"].append({"text": f"Ocena anulowana. Powód: {record.get('status_reason') or 'nie podano'}"})
    if record.get("supersedes_id"):
        risk["note"].append({"text": f"Poprawka oceny {record['supersedes_id']}"})
    entries.append({"fullUrl": _urn(), "resource": risk, "request": {"method": "POST", "url": "RiskAssessment"}})

    return {"resourceType": "Bundle", "type": "transaction", "timestamp": when, "entry": entries}
