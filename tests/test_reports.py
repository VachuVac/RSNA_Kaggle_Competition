import pytest

from rsna.preprocess.reports import detect_language


@pytest.mark.parametrize(
    ("report", "language"),
    [
        ("Findings: There is a mild knee effusion. The menisci are intact.", "en"),
        ("Rotura del cuerno posterior del menisco interno con derrame sin edema.", "es"),
        ("Medial menisküs arka boynuzunda yırtık ile uyumlu sinyal. Ön çapraz bağ normaldir.", "tr"),
        ("Der Innenmeniskus zeigt einen Riss im Hinterhorn, keine Ergussbildung.", "de"),
        ("Prednje ukršteni ligament je uredne debljine i intenziteta signala.", "hr"),
        ("Het mediale meniscus toont een scheur, geen effusie in de knie.", "nl"),
        ("ΜΡ γόνατος: Ρήξη του οπίσθιου κέρατος του έσω μηνίσκου.", "el"),
        ("МР данни за ставен излив. Медиалният менискус е с лезия на задния рог.", "bg"),
        ("Определяется разрыв заднего рога медиального мениска, выпот.", "ru"),
    ],
)
def test_report_language_from_script_and_function_words(report, language):
    assert detect_language(report) == language


def test_report_without_recognisable_words_is_other():
    assert detect_language("12345 mm 3T") == "other"
