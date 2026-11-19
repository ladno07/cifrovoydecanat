"""Глоссарий разговорных слов: разбор файла и расширение запроса."""

from app.rag.glossary import Glossary

TEXT = """
# комментарий
хвост*, долг* = академическая задолженность
не сдал* = академическая задолженность, повторная аттестация
военкомат*, военник* = военный комиссариат
академ = академический отпуск
сломанная строка без знака равенства
пусто =
"""


def test_expand_adds_official_terms() -> None:
    g = Glossary.parse(TEXT)
    assert g.expand("Сколько времени на закрытие хвостов?") == (
        "Сколько времени на закрытие хвостов? (академическая задолженность)"
    )
    assert g.expand("Справка в военник сколько ждать?").endswith("(военный комиссариат)")


def test_multiword_and_dedup() -> None:
    g = Glossary.parse(TEXT)
    assert g.terms("Не сдал экзамен, долги копятся") == [
        "академическая задолженность",
        "повторная аттестация",
    ]


def test_exact_word_without_star_and_word_boundaries() -> None:
    g = Glossary.parse(TEXT)
    assert g.terms("Как уйти в академ?") == ["академический отпуск"]
    assert g.terms("Академическая разница") == []  # «академ» без «*» — только целое слово
    assert g.terms("Подолгу жду ответа") == []  # «долг*» не срабатывает внутри слова


def test_no_match_and_existing_term_not_duplicated() -> None:
    g = Glossary.parse(TEXT)
    assert g.expand("Когда сессия?") == "Когда сессия?"
    q = "Долг: какой срок ликвидации, академическая задолженность"
    assert g.expand(q) == q


def test_bundled_glossary_loads() -> None:
    g = Glossary.load()
    assert "академическая задолженность" in g.terms("завалил экзамен")
