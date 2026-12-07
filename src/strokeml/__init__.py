"""StrokeML - model ryzyka udaru mózgu z wyjaśnieniami SHAP.

Moduły odpowiadają kolejnym etapom pracy (notatniki 02-04):
    config    - ścieżki, kolumny i parametry
    data      - wczytanie, czyszczenie, podział train/test
    features  - kodowanie zmiennych, preprocessing, dane pojedynczego pacjenta
    modeling  - modele, strojenie hiperparametrów, próg decyzyjny, metryki
    explain   - wartości SHAP i ich czytelny opis
    train     - cały pipeline jednym poleceniem: python -m strokeml.train
    predict   - ocena ryzyka jednego pacjenta (używa jej aplikacja)
"""
