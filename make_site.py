"""Build the GitHub Pages site (docs/) from the Russian web map in map/.

Usage: python make_site.py

Writes docs/{en,de,ru}/index.html (translated copies of map/index.html), docs/data/ (copy of map/data),
docs/index.html (language chooser) and docs/.nojekyll.
"""
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC, DOCS = ROOT / "map", ROOT / "docs"
REPO = "https://github.com/Ilyas-ku/RD"

# (Russian, English, German); replaced longest first, every Russian string must occur in the source
T = [
    ("Возраст зданий Франкфурта", "Building age in Frankfurt", "Gebäudealter in Frankfurt am Main"),
    ("Карта зданий Франкфурта, окрашенных по году постройки", "Map of Frankfurt buildings coloured by year of construction",
     "Karte der Frankfurter Gebäude, eingefärbt nach Baujahr"),
    ("Загрузка данных…", "Loading data…", "Daten werden geladen…"),
    ("Год постройки зданий Франкфурта", "When was Frankfurt built?", "Wann wurde Frankfurt gebaut?"),
    ("Каждый контур окрашен по году постройки: точному, если он известен, иначе по середине оценённого интервала.",
     "Each footprint is coloured by year of construction: the exact year if known, otherwise the middle of the estimated range.",
     "Jeder Grundriss ist nach Baujahr eingefärbt: nach dem genauen Jahr, falls bekannt, sonst nach der Mitte des geschätzten Zeitraums."),
    ("Фильтры и цифры", "Filters and figures", "Filter und Zahlen"),
    ("Откуда значение", "Where the value comes from", "Herkunft des Werts"),
    ("Год из источника (OSM, Википедия, реестр памятников)", "Year from a source (OSM, Wikipedia, monument register)",
     "Jahr aus einer Quelle (OSM, Wikipedia, Denkmalverzeichnis)"),
    ("Оценка: перепись + модель", "Estimate: census + model", "Schätzung: Zensus + Modell"),
    ("Период строительства посёлка (Википедия + OSM)", "Construction period of the housing estate (Wikipedia + OSM)",
     "Bauzeit der Siedlung (Wikipedia + OSM)"),
    ("Взято от соседнего основного здания", "Taken from the neighbouring main building", "Vom benachbarten Hauptgebäude übernommen"),
    ("Нет данных", "No data", "Keine Daten"),
    ("<legend>Годы</legend>", "<legend>Years</legend>", "<legend>Jahre</legend>"),
    ('aria-label="с года"', 'aria-label="from year"', 'aria-label="ab Jahr"'),
    ('aria-label="по год"', 'aria-label="to year"', 'aria-label="bis Jahr"'),
    ("Наведите или нажмите на здание, чтобы увидеть год и его источник. Оценки — вероятностные: точный класс верен примерно в 68% случаев.",
     "Hover over or tap a building to see its year and source. Estimates are probabilistic: the exact class is right in about 68% of cases.",
     "Zeigen Sie auf ein Gebäude oder tippen Sie darauf, um Baujahr und Quelle zu sehen. Schätzungen sind Wahrscheinlichkeiten: "
     "Die genaue Klasse stimmt in etwa 68 % der Fälle."),
    ("Источники и лицензии", "Sources and licences", "Quellen und Lizenzen"),
    ("Данные карты — производная база данных; распространяются по лицензии ", "The map data is a derived database, distributed under ",
     "Die Kartendaten sind eine abgeleitete Datenbank und stehen unter der Lizenz "),
    ("Годы для большинства зданий — оценка модели, а не официальные сведения.",
     "For most buildings the year is a model estimate, not an official record.",
     "Für die meisten Gebäude ist das Baujahr eine Modellschätzung, keine amtliche Angabe."),
    ("Контуры зданий: ", "Building footprints: ", "Gebäudegrundrisse: "),
    ("© Участники ", "© ", "© "),
    ("OpenStreetMap</a>, ODbL 1.0.", "OpenStreetMap</a> contributors, ODbL 1.0.", "OpenStreetMap</a>-Mitwirkende, ODbL 1.0."),
    ("Википедия (списки памятников, статьи, список посёлков), ", "Wikipedia (monument lists, articles, list of housing estates), ",
     "Wikipedia (Denkmallisten, Artikel, Liste der Siedlungen), "),
    ("Кадастр ALKIS, 3D-модель LoD2, исторические аэрофото 1952/53: ",
     "ALKIS cadastre, LoD2 3D building model, historical aerial photos 1952/53: ",
     "ALKIS, 3D-Gebäudemodell LoD2, historische Luftbilder 1952/53: "),
    ("Реестр памятников: Landesamt für Denkmalpflege Hessen (DenkXweb). Условия использования в сервисе не указаны.",
     "Monument register: Landesamt für Denkmalpflege Hessen (DenkXweb). The service states no terms of use.",
     "Denkmalverzeichnis: Landesamt für Denkmalpflege Hessen (DenkXweb). Der Dienst nennt keine Nutzungsbedingungen."),
    ("В сервисе указано: ограничений нет.", "The service states no restrictions.", "Laut Dienst keine Einschränkungen."),
    ("Приблизить", "Zoom in", "Vergrößern"),
    ("Отдалить", "Zoom out", "Verkleinern"),
    ("Весь город", "Whole city", "Ganze Stadt"),
    (" МБ", " MB", " MB"),
    ('"зданий на карте"', '"buildings on the map"', '"Gebäude auf der Karte"'),
    ('"год из источника"', '"year from a source"', '"Jahr aus einer Quelle"'),
    ('"оценено"', '"estimated"', '"geschätzt"'),
    ('"от соседа или без данных"', '"from a neighbour or no data"', '"vom Nachbarn oder ohne Daten"'),
    ('"Год из источника"', '"Year from a source"', '"Jahr aus einer Quelle"'),
    ("Век из источника", "Century from a source", "Jahrhundert aus einer Quelle"),
    ("Оценка: перепись Zensus + модель", "Estimate: Zensus census + model", "Schätzung: Zensus + Modell"),
    ("Взято от ближайшего основного здания", "Taken from the nearest main building", "Vom nächsten Hauptgebäude übernommen"),
    ("список памятников Википедии", "Wikipedia monument list", "Wikipedia-Denkmalliste"),
    ("статья Википедии", "Wikipedia article", "Wikipedia-Artikel"),
    ("текст реестра памятников", "monument register text", "Text des Denkmalverzeichnisses"),
    ("`до ${hi[i]+1}`", "`before ${hi[i]+1}`", "`vor ${hi[i]+1}`"),
    ("вероятность класса ", "class probability ", "Wahrscheinlichkeit der Klasse "),
    ("на аэрофото 1952/53 его нет", "not on the 1952/53 aerial photo", "auf dem Luftbild 1952/53 nicht vorhanden"),
    ("стоит на аэрофото 1952/53", "visible on the 1952/53 aerial photo", "auf dem Luftbild 1952/53 vorhanden"),
    ("в 1953 году на этом месте руина", "a ruin stood here in 1953", "1953 stand hier eine Ruine"),
    ("нежилое здание", "non-residential building", "Nichtwohngebäude"),
    ("зданий по годам · яркая часть — год из источника · шкала по корню",
     "buildings per year · bright part: year from a source · square-root scale",
     "Gebäude pro Jahr · heller Teil: Jahr aus einer Quelle · Wurzelskala"),
    ('"зданий по годам"', '"buildings per year"', '"Gebäude pro Jahr"'),
    ("до 1860 →", "before 1860 →", "vor 1860 →"),
    ("до 1860 и «до 1919» показаны на 1840 и 1895", "'before 1860' and 'before 1919' are shown at 1840 and 1895",
     "„vor 1860“ und „vor 1919“ sind bei 1840 und 1895 dargestellt"),
    ("Загрузка контуров", "Loading footprints", "Grundrisse werden geladen"),
    ("Распаковка…", "Unpacking…", "Entpacken…"),
    ("Рисую…", "Drawing…", "Zeichnen…"),
    ("Не удалось загрузить данные: ", "Could not load data: ", "Daten konnten nicht geladen werden: "),
]
LOCALE = {"en": "en-GB", "de": "de-DE", "ru": "ru-RU"}
LANGS = [("en", "English"), ("de", "Deutsch"), ("ru", "Русский")]

CSS = ".langs{margin:0 0 10px;font-size:13px;color:var(--mut)}.langs a{color:#8fb4ff}.langs b{color:var(--ink)}\n"


def langbar(lang):
    items = [f"<b>{code.upper()}</b>" if code == lang else f'<a href="../{code}/" hreflang="{code}">{code.upper()}</a>'
             for code, _ in LANGS]
    return f'<p class="langs">{" · ".join(items)} · <a href="{REPO}">GitHub</a></p>'


def build(src, lang):
    s = src
    s = re.sub(r'<meta name="claude:search"[^>]*>\n', "", s)
    if lang != "ru":
        col = {"en": 1, "de": 2}[lang]
        for row in sorted(T, key=lambda r: -len(r[0])):
            assert row[0] in s, f"missing in source: {row[0]}"
            s = s.replace(row[0], row[col])
        s = s.replace('<html lang="ru">', f'<html lang="{lang}">').replace("deed.ru", f"deed.{lang}")
        left = re.findall(r"[А-Яа-яЁё]+", s)
        assert not left, f"untranslated ({lang}): {sorted(set(left))[:20]}"
    s = s.replace('"ru-RU"', f'"{LOCALE[lang]}"')
    s = s.replace('fetch("data/', 'fetch("../data/').replace('fetchBytes("data/', 'fetchBytes("../data/')
    s = s.replace("</style>", CSS + "</style>", 1)
    s = re.sub(r"(<h1>.*?</h1>)", lambda m: m.group(1) + "\n  " + langbar(lang), s, count=1)
    return s


src = (SRC / "index.html").read_text(encoding="utf-8")
assert src.count('fetch("data/') + src.count('fetchBytes("data/') == 3
for lang, _ in LANGS:
    out = DOCS / lang / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(src, lang), encoding="utf-8")
shutil.copytree(SRC / "data", DOCS / "data", dirs_exist_ok=True)
(DOCS / ".nojekyll").write_text("")
links = "".join(f'<li><a href="{c}/" hreflang="{c}">{n}</a></li>' for c, n in LANGS)
(DOCS / "index.html").write_text(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Building age in Frankfurt · Gebäudealter in Frankfurt</title>
<script>
const l=(navigator.languages||[navigator.language||"en"]).map(x=>x.slice(0,2).toLowerCase()).find(x=>["en","de","ru"].includes(x))||"en";
location.replace(l+"/");
</script>
<style>body{{background:#0b1433;color:#eef1fb;font:16px/1.5 system-ui,sans-serif;padding:32px}}a{{color:#8fb4ff}}</style>
</head>
<body>
<h1>Building age in Frankfurt · Gebäudealter in Frankfurt</h1>
<ul>{links}</ul>
</body>
</html>
""", encoding="utf-8")
print("docs/ written:", [l for l, _ in LANGS])
