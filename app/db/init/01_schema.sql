-- Schemat bazy kalkulatora (PostgreSQL 17).
-- Kontener bazy wykonuje ten skrypt automatycznie przy pierwszym uruchomieniu, gdy wolumen z danymi jest pusty.
--
-- Kalkulator ma być częścią systemu szpitalnego. Logowanie, uprawnienia, szyfrowanie i rejestr dostępu
-- zapewnia system nadrzędny. Baza przechowuje tylko oceny, w postaci zgodnej z zasobem FHIR RiskAssessment,
-- dzięki czemu można je przekazać do systemu szpitalnego (GET /api/assessments/{id}/fhir).

-- Tabela ocen. Zapisane oceny traktowane są jak dokumentacja medyczna, dlatego nie można ich edytować
-- ani usuwać. Pilnuje tego wyzwalacz zdefiniowany niżej.
-- Ocena anulowana, np. zapisana dla niewłaściwego pacjenta, otrzymuje status 'entered-in-error' i powód.
-- Poprawka danych jest nowym rekordem ze statusem 'amended', a supersedes_id wskazuje poprzednią ocenę.
-- Nazwy statusów pochodzą ze standardu FHIR (RiskAssessment.status). W interfejsie wyświetlane są
-- jako „anulowana” i „poprawka”.
CREATE TABLE assessments (
    -- Identyfikator UUID jest losowy, dlatego nie zdradza liczby ani kolejności ocen.
    id            UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    -- Data i godzina zapisu ze strefą czasową.
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- CHECK dopuszcza tylko trzy wartości statusu.
    status        TEXT        NOT NULL DEFAULT 'final'
                  CHECK (status IN ('final', 'amended', 'entered-in-error')),
    -- REFERENCES sprawdza, czy poprawiana ocena istnieje w tabeli.
    supersedes_id UUID        REFERENCES assessments(id),
    -- Pseudonim nadany przez lekarza, np. P-0423. Nigdy numer PESEL.
    patient_ref   TEXT,
    -- Wersja modelu. Po jego aktualizacji nadal wiadomo, którym modelem policzono stare wyniki.
    model_version TEXT        NOT NULL,
    app_version   TEXT        NOT NULL,
    -- Wartości wpisane przez lekarza (z jednostkami) i przeliczone dane wejściowe modelu.
    -- JSONB przechowuje dane o zagnieżdżonej strukturze i pozwala wyszukiwać w nich pola.
    inputs        JSONB       NOT NULL,
    -- Ryzyko, próg, decyzja, wartość bazowa i wszystkie wartości SHAP, tak jak widział je lekarz.
    outputs       JSONB       NOT NULL,
    -- Powód anulowania, wypełniany tylko przy statusie 'entered-in-error'.
    status_reason TEXT,
    -- Poprawka zawsze wskazuje poprzednią ocenę, a ocena niebędąca poprawką nie wskazuje żadnej.
    -- Wyjątkiem jest ocena anulowana, która zachowuje wcześniejsze powiązanie.
    CONSTRAINT amended_has_parent CHECK (status = 'entered-in-error' OR (status = 'amended') = (supersedes_id IS NOT NULL)),
    -- Ocena anulowana musi mieć niepusty powód, a pozostałe oceny nie mogą go mieć.
    CONSTRAINT cancel_has_reason CHECK ((status = 'entered-in-error') = (status_reason IS NOT NULL AND btrim(status_reason) <> ''))
);
-- Każda ocena może mieć najwyżej jedną poprawkę.
CREATE UNIQUE INDEX assessments_one_correction ON assessments (supersedes_id) WHERE supersedes_id IS NOT NULL;
-- Indeks przyspiesza wyświetlanie historii od najnowszej oceny.
CREATE INDEX assessments_created ON assessments (created_at DESC);

-- Funkcja wyzwalacza sprawdza każdą próbę zmiany lub usunięcia oceny.
-- OLD to wiersz przed zmianą, a NEW po zmianie. RAISE EXCEPTION przerywa operację z komunikatem.
CREATE FUNCTION assessments_immutable() RETURNS trigger AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'Ocen nie usuwa się – anuluj ocenę (status entered-in-error z powodem).';
    END IF;
    -- Jedyna dozwolona zmiana to anulowanie: zmiana statusu z final lub amended na entered-in-error
    -- razem z powodem. Wszystkie pozostałe pola muszą pozostać bez zmian.
    -- IS DISTINCT FROM porównuje wartości poprawnie także wtedy, gdy któraś z nich jest pusta (NULL).
    IF (NEW.id, NEW.created_at, NEW.supersedes_id, NEW.patient_ref, NEW.model_version, NEW.app_version, NEW.inputs, NEW.outputs)
       IS DISTINCT FROM
       (OLD.id, OLD.created_at, OLD.supersedes_id, OLD.patient_ref, OLD.model_version, OLD.app_version, OLD.inputs, OLD.outputs)
       OR NOT (OLD.status IN ('final', 'amended') AND NEW.status = 'entered-in-error') THEN
        RAISE EXCEPTION 'Ocen się nie edytuje – poprawka to nowy rekord (supersedes_id).';
    END IF;
    RETURN NEW;
END $$ LANGUAGE plpgsql;

-- Wyzwalacz uruchamia funkcję przed każdą zmianą i każdym usunięciem wiersza.
-- Zasady obowiązują więc także wtedy, gdy ktoś zmienia dane bezpośrednio w bazie, z pominięciem aplikacji.
CREATE TRIGGER assessments_no_edit BEFORE UPDATE OR DELETE ON assessments
    FOR EACH ROW EXECUTE FUNCTION assessments_immutable();
