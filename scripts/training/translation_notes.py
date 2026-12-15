"""
The notes the translator model wrote into its translations, and their removal.

Now and then Latxa did not only translate: it introduced the text ("Here is the translation:",
also where two translated pieces were joined), commented on it ("Note: The translation keeps
the original tone..."), explained a Basque word ("Note: 'txotx' refers to..."), said a text
needed no translation ("No translation is needed as the text is already in English.") or
chatted ("I hope this helps!"). strip_notes() removes each such note unless the Basque source
has one of its kind too (a source that itself says "Itzulpena:", "Oharra: ...", "ez du
itzulpenik behar"...); when the source has fewer, the notes nearest to the source's are kept.
A note is only taken for one when it is about the translation or the model's own work: a
"Note:" of the document's own ("Note: Prices are for...") stays.

    strip_notes(lang, translation, source) -> (translation without its notes, what was removed)

If a translation was nothing but such notes, it becomes its source, which the model said needed
no translation (the source being English or Spanish already, or names, codes, lists), unless
the source is Basque: then it is left as it was.
"""
import re

I, M = re.I, re.M
LINE = r"[ \t>*#_]*"

SRC = {k: re.compile(v, I | M) for k, v in {
    "preface": r"^[ \t>*#_\-\d.)(]*(?:\S+[ \t]){0,2}(?:itzulpen\w*|itzultzaile\w*|itzulia[ \t]*:|translation\w*|traducci\w*)",
    "preface_here": (r"hona (?:hemen )?(?:\S+ ){0,6}itzulpen|hemen (?:dago |da )?itzulpena\b|hemen duzue? itzulpen|here(?: is|'s|’s| are) (?:the |a )?(?:\S+ ){0,3}translation"
                     r"|aqu[ií] (?:est[aá]|tienes) (?:la )?(?:\S+ ){0,3}traducci|se ofrece la traducci"),
    "note": (r"(?:^|\()[ \t*#_\-]*(?:\S+[ \t]){0,2}ohar\w*[^\n]{0,300}?(?:itzul|jatorrizko|translat|traduc)"
             r"|itzultzaile\w* ohar|\bN\. ?del ?T\.|\(I\.O\.\)|\(it\.\)"),
    "gloss": r"(?:^|\()[ \t*#_\-]*(?:\S+[ \t]){0,2}(?:ohar\w*|oarra|nota|notas|note|notes|n\.\s?b\.?|kontuan (?:izan|hartu))\b",
    "remark": r"itzul|euskarat|gaztelaniarat|ingeleserat|erdarat|translat|traduc",
    "none": (r"itzulpen\w* (?:ez|gabe|beharrik)|ez (?:du|dute|da|dira) itzulpen|ezin da itzuli|itzuli beharrik|itzuli (?:behar|beharra) ez"
             r"|no translation|no requiere traducci|no necesita traducci|no es necesario traducir"),
    "chat": r"lagungarri|lagun(?:du|tzen|duko|garria)|baliagarri|balio(?:ko)? (?:izan|du)|zerbitzatuko|espero dut|\bhope\b|espero que",
}.items()}

RULES = {
 "en": dict(
  preface_here=(r"(?:(?:^|(?<=[.!?:\"”)] ))[ \t>*#_\"“]*(?:(?:alternatively|also|additionally|however|finally|and|so|now|below|based on the (?:provided|given) text),? ){0,2}"
                r"here(?: is|'s|’s| are) (?:the |a |my |your )?(?:[\w-]+ ){0,4}translations?\b[^\n:]{0,120}[ \t*_]*:"
                r"|(?<=\s)here(?: is|'s) the translation of the (?:given|provided|above|following) text[^\n:]{0,80}:"
                r"|(?<=\s)(?-i:Here)(?: is|'s) the translation(?: of [^\n:)]{1,60})?[:)]|(?:(?<=, so )|(?<=, and )|(?<=; ))here(?: is|'s) the translation(?: of [^\n:]{1,60})?:)"),
  preface=(r"^" + LINE + r"(?:(?:[\w-]+ ){0,2}translation(?: of (?:the |this |each )?(?:[\w-]+ ){0,5}(?:text|passage|document|title|paragraph|content|sentence|part|section)s?)?(?: (?:in)?to english)?"
           r"|the (?:english )?translation(?: of [^\n:]{1,80})? (?:is|would be|reads)"
           r"|[^\n]{1,120}? (?:translates|is translated|(?:can|could|may|might|would) be translated) (?:(?:in)?to(?: english)?(?: as)?|as)"
           r")[ \t*_]*:"),
  preface_line=r"^[ \t*#_]*(?:translation \d+|translator'?s report)[ \t*_:]*$",
  note_line=r"^[ \t>*#_\[]*(?:translator'?s?'? |translation |editor'?s? )?notes?(?: (?:to|for) (?:the )?(?:editor|reader|translator)s?)?[ \t*_]*:",
  note_paren=r"\((?:translator'?s?'? |translation )?note\s*:[^()\n]*(?:\([^()\n]*\)[^()\n]*)*(?:\)|$)",
  strong=(r"translat|\boriginal (?:text|term|word|title|meaning|format|style|tone|structure)s?\b|\bsource text\b|\b(?:provided|given|above) text\b"
          r"|\btone\b|\bfaithful(?:ly)? to the (?:original|source)|\btranscri|\btypos?\b|\bspelling (?:error|mistake)s?\b|\b(?:is|are) (?:also )?(?:acceptable|more commonly used)\b"
          r"|\b(?:I|we) (?:have |'ve )?(?:\w+ly )?(?:translated|rendered|transcribed)\b"
          r"|\b(?:I|we) (?:have |'ve )?(?:\w+ly )?(?:kept|left|maintained|preserved|retained|used|corrected|added|removed|omitted|chosen|opted|changed|made|assumed)\b[^.\n]{0,80}?\b(?:original|Basque|term|word|name|title|text|phrase|expression|spelling|format)"),
  gloss=(r"^[ \t(*_]*(?:[\"'“‘][^\"'”’\n]{1,60}[\"'”’](?:\s*\([^)\n]{1,40}\))?,? (?:is an?|is the|are|was an?|is used|stands for|refers to|means)\b"
         r"|(?!(?:There|It|This|That|These|Those|They|We|You|He|She|I|The|A|An|All|Some|Each|Every|Our|Your|Their|His|Her|Its|Here|What|One|Everything|Everyone|Price|Prices|Date|Dates|Registration|Entry|Admission|Ticket|Tickets|Places|Participation|Access|Attendance|Payment|Parking|Food|Lunch|Dinner)\b)"
         r"[A-Z][\w\-.]*(?:[ \-][A-Z][\w\-.]*){0,4}(?:\s*\([^)\n]{1,40}\))?,? (?:is an?|is the|was an?|stands for|refers to|means)\b)"),
  process=(r"\bI (?:have |'ve )?(?:\w+ly )?(?:made|corrected|added|removed|changed|replaced|fixed|adjusted|tried|attempted|kept|left|omitted|assumed|used)\b"
           r"|\b(?:has|have) been (?:removed|changed|corrected|added|replaced|omitted|kept|left)\b[^.\n]{0,80}?(?:text|translation|original|output|paragraph|footnote|repetition|sentence|word|\"|')"),
  none=(r"no translation (?:is |was )?(?:needed|necessary|required|provided)|does(?: not|n't) (?:need|require) (?:a |any )?translation"
        r"|(?:provided|given|above|following|source) text (?:is|appears to be|seems to be) (?:already |entirely |mostly )*(?:written )?in (?:english|spanish|basque|french)"
        r"|original text is already (?:written )?in (?:english|spanish)"
        r"|\btext (?:is|appears to be|seems to be) already (?:written )?in (?:english|spanish)|\bis already in english\b|remains? (?:the same|unchanged) in english"),
  remark=(r"would you like me to (?:translate|continue|provide)|(?:continue|keep) translating|\bi (?:can|could) (?:also )?(?:translate|provide (?:a |the )?translation)"
          r"|the translation (?:is|was) (?:correct|accurate|faithful|done|complete)|here(?: is|'s|’s) the (?:rest|remainder) of the (?:text|translation)"
          r"|\b(?:is|are|was|were) (?:not|left) (?:translated|untranslated) (?:as|because|since)\b|\bthe (?:text|content) you (?:have )?provided\b|\bthe provided text (?:appears|seems|is|contains|does)\b"
          r"|\bthe rest of the text (?:appears|seems) to be\b|\bthe rest of the text (?:is|was|has) not (?:been )?(?:translated|provided|related|included)|\btranslation of the rest of the text\b|\bI am an? (?:\w+ )?(?:to \w+ )?translator\b|\bI(?:'ll| will) do my best to (?:provide|translate)|\btranslation continues\b"
          r"|\b(?:I|we) (?:have |'ve )?(?:\w+ly )?(?:translated|kept|left|maintained|preserved|retained|rendered|corrected|omitted) (?:the|it|this|them|some|all|any|a|an)\b[^.\n]{0,200}?"
          r"(?:translat\w*|the original (?:text|term|word|title|name|meaning|format|style|tone|structure)|source text|in the original|untranslated)"),
  chat=(r"\bi hope (?:this|the) translation (?:helps|is helpful|meets your)|\bi hope this helps!? let me know if you have any (?:further |other |more )?questions"
        r"|\blet me know if you (?:would like|want|need) me to (?:translate|continue|provide|make)"
        r"|\blet me know if you (?:need|have|want|would like) (?:any )?(?:further |more |additional )?(?:help|assistance|changes|modifications|clarifications?|adjustments|questions) (?:with|on|about|regarding|to) (?:the|this|my) translation"),
 ),
 "es": dict(
  preface_here=(r"(?:^|(?<=[.!?:] ))[ \t>*#_\"“]*(?:(?:sin embargo|además|también|a continuación|alternativamente),? )?"
                r"(?:aqu[ií] (?:est[aá]|tienes|tiene|va|te dejo|les dejo|se presenta|se muestra) (?:la |una |mi )?(?:[\w-]+ ){0,3}(?:traducci[oó]n(?:es)?|correcci[oó]n|versi[oó]n)\b"
                r"|here(?: is|'s) (?:the |a )?(?:[\w-]+ ){0,4}translation)[^\n:]{0,120}[ \t*_]*:"
                r"|(?:^|(?<=[.!?] ))[^\n.!?:]{0,120}, aqu[ií] (?:est[aá]|tienes) la traducci[oó]n[^\n:.]{0,60}[:)]"),
  preface=(r"^" + LINE + r"(?:(?:[\w-]+ ){0,2}traducci[oó]n(?: (?:al|en) (?:español|castellano))?(?: de(?:l| la| los| las)? (?:[\w-]+ ){0,5}(?:texto|pasaje|documento|título|párrafo|contenido|frase|parte|sección)s?(?: en euskera)?)?(?: (?:al|en) (?:español|castellano))?"
           r"|la traducci[oó]n (?:al (?:español|castellano) )?(?:de[^\n:]{1,80} )?(?:es|ser[ií]a|quedar[ií]a)"
           r"|[^\n]{0,120}?(?:se traduce|se traducir[ií]a|podr[ií]a traducirse|puede traducirse|se (?:puede|podr[ií]a) traducir) (?:al (?:español|castellano) )?(?:como|por|a)"
           r")[ \t*_]*:"),
  preface_line=r"^[ \t*#_]*(?:(?:traducci[oó]n|translation) \d+|informe del traductor)[ \t*_:]*$",
  note_line=r"^[ \t>*#_\[]*(?:notas?(?: (?:del|de la) (?:traductor|traductora|traducci[oó]n|editor|redacci[oó]n))?|N\. ?del ?T\.|note|translator'?s note)[ \t*_]*:",
  note_paren=r"\((?:nota(?: (?:del|de la) (?:traductor|traducci[oó]n))?|N\. ?del ?T\.|note)\s*:?[^()\n]*(?:\([^()\n]*\)[^()\n]*)*(?:\)|$)",
  strong=(r"traduc|translat|\btexto (?:original|fuente|proporcionado)\b|\btono\b|\bfiel(?:mente)? al (?:original|texto)"
          r"|\btranscripci|\berrores? (?:tipogr|ortogr)|\bfaltas de ortograf"
          r"|\b(?:he|hemos) (?:\w+mente )?(?:traducido|transcrito)\b|\bse (?:ha|han) (?:traducido|transcrito)\b"
          r"|\b(?:he|hemos|se (?:ha|han)) (?:\w+mente )?(?:mantenido|dejado|conservado|respetado|utilizado|corregido|omitido|optado|realizado|añadido|preferido|cambiado|adaptado)\b[^.\n]{0,80}?"
          r"\b(?:original|euskera|vasco|término|palabra|nombre|título|texto|frase|expresión|ortografía|formato|estilo)"),
  gloss=(r"^[ \t(*_]*(?:[\"'“‘«][^\"'”’»\n]{1,60}[\"'”’»](?:\s*\([^)\n]{1,40}\))?,? (?:es (?:un|una|el|la)|son (?:unos|unas|los|las)|significa|se refiere a|hace referencia a)\b"
         r"|(?!(?:Esto|Este|Esta|Eso|Ese|Esa|Hay|El|La|Los|Las|Lo|Un|Una|Todo|Todos|Toda|Todas|Nuestro|Nuestra|Su|Sus|Mi|Tu|Aquí|Precio|Precios|Inscripción|Entrada|Plazas|Acceso|Pago|Comida|Cena|Fecha|Fechas)\b)"
         r"[A-ZÁÉÍÓÚÑ][\w\-.]*(?:[ \-][A-ZÁÉÍÓÚÑ][\w\-.]*){0,4}(?:\s*\([^)\n]{1,40}\))?,? (?:es (?:un|una|el|la)|significa|se refiere a|hace referencia a)\b)"),
  process=(r"\bhe (?:\w+mente )?(?:realizado|agregado|añadido|eliminado|cambiado|corregido|intentado|ajustado|sustituido|reemplazado|mantenido|dejado|utilizado|optado)\b"
           r"|\bse (?:ha|han) (?:eliminado|cambiado|corregido|añadido|agregado|sustituido|reemplazado|mantenido|dejado|optado)\b[^.\n]{0,80}?(?:texto|traducci|original|párrafo|repetici|frase|palabra|título|\"|«|')"),
  none=(r"no (?:se )?(?:necesita|requiere|precisa) (?:ser traducid[oa]|traducci[oó]n|traducirse)|no es necesario traducir(?:lo|la)?|no hay nada que traducir|no translation (?:is )?(?:needed|necessary|required)"
        r"|texto (?:proporcionado|anterior|siguiente|fuente) (?:ya )?(?:est[aá]|parece estar|se encuentra) (?:ya |completamente |escrito |redactado )*en (?:español|castellano|inglés|euskera|franc[eé]s)"
        r"|texto original ya (?:est[aá]|se encuentra) (?:escrito |redactado )?en (?:español|castellano)|\bno (?:se encontr[oó]|hay|es) (?:una )?traducci[oó]n necesaria|traducci[oó]n (?:al español )?no (?:es )?necesaria"
        r"|\btexto ya (?:est[aá]|se encuentra) (?:escrito |redactado )?en (?:español|castellano|inglés)"
        r"|se traduce (?:al (?:español|castellano) )?como está|ya que (?:ya )?est[aá] (?:escrito )?en (?:español|castellano)"),
  remark=(r"(?:la )?versión en euskera(?: \(vasco\))? parece|\b(?:quieres|quiere|deseas|desea|prefieres|prefiere|necesitas|necesita) que (?:lo |la )?(?:traduzca|continúe (?:con la traducción|traduciendo))"
          r"|si se desea,? (?:se puede|puedo|podemos) (?:traducir|adaptar)"
          r"|\bpuedo (?:adaptarlo|traducir(?:lo|la)?|proporcionar (?:la|una) traducción|revisarla)[^.?\n]{0,60}\bsi (?:lo )?(?:desea|deseas|prefiere|prefieres|necesita|necesitas|quiere|quieres)"
          r"|\bsi (?:lo )?(?:desea|deseas|prefiere|prefieres|necesita|necesitas|quiere|quieres)[^.?\n]{0,40}\bpuedo (?:adaptarlo|traducir(?:lo|la)?|proporcionar (?:la|una) traducción|revisarla|volver a)"
          r"|se proporciona la traducci[oó]n|la traducci[oó]n (?:al español )?es (?:correcta|fiel|precisa|exacta)|parece que hay una parte en euskera"
          r"|\bno se (?:ha|han) traducido (?:el|la|los|las) (?:[\w-]+ ){0,3}(?:texto|párrafo|parte|sección|frase|oración|enlace|pregunta)s?\b[^.\n]{0,100}?(?:ya que|porque|puesto que)|\bel texto (?:que (?:me )?(?:has|ha) proporcionado|que proporcionaste|proporcionado (?:parece|es|contiene|no))\b"
          r"|\bel resto del texto (?:parece ser|no se ha traducido|no ha sido traducido|no est[aá] relacionado)|\bsi se refiere a(?:l)? (?:título|contenido|texto|encabezado)|la traducci[oó]n al (?:euskera|vasco|inglés)(?: \(vasco\))? (?:también )?(?:parece (?:correcta|incorrecta|ser)|es (?:correcta|incorrecta)|tiene (?:algunos )?errores)"
          r"|\bhe (?:\w+mente )?(?:traducido|mantenido|dejado|conservado|respetado|corregido|omitido) (?:el|la|los|las|esto|este|esta|algunos|algunas|todo|todos)\b[^.\n]{0,200}?"
          r"(?:traduc\w*|(?:texto|término|palabra|título|nombre|significado|formato|estilo|tono|estructura)s? original(?:es)?|(?:término|palabra|nombre|texto)s? (?:en )?(?:euskera|vasco)|texto fuente)"),
  chat=r"\bespero que (?:esta|la) traducci[oó]n (?:te |le |les )?(?:sirva|ayude|resulte|sea)",
 ),
}
for _r in RULES.values():
    for _k in list(_r):
        _r[_k] = re.compile(_r[_k], M if _k == "gloss" else I | M)
KINDS = ("preface_here", "preface", "note", "gloss", "none", "remark", "chat")
STOP = {"en": set("the and of to in is for with on that this are be as by it from at or an was have has not you your we our".split()),
        "es": set("de la que el en y los del las por con una para es se al lo como más pero sus le ya o este porque esta entre cuando muy sin sobre también".split()),
        "eu": set("eta da du ez bat ere edo baina dira zen dute egin izan dago behar dela zuen beste hau hori honek dugu duzu baino zer nola".split())}
SENT_END = re.compile(r"[.!?…](?=[\s\"”»)]|$)|$", M)
QUOTES = {'"': '"', "“": "”", "«": "»", "'": "'"}


def lang_of(text):
    """en, es or eu by their commonest words; None if unclear (lists, names, codes)."""
    words = re.findall(r"[a-záéíóúñü]+", text.lower())[:3000]
    if len(words) < 3:
        return None
    score = {l: sum(w in S for w in words) / len(words) for l, S in STOP.items()}
    best = max(score, key=score.get)
    return best if score[best] >= 0.08 and score[best] > 2 * sorted(score.values())[-2] else None


def has_basque(text):
    return any(len(line) >= 30 and lang_of(line) == "eu" for line in text.split("\n"))


def _line(t, a):
    ls = t.rfind("\n", 0, a) + 1
    le = t.find("\n", a)
    return ls, (len(t) if le < 0 else le)


def _sentence(t, a, b):
    """The sentence holding t[a:b] within its line; the parenthesis, if it is in one."""
    ls, le = _line(t, a)
    op, cl = t.rfind("(", ls, a), t.find(")", b, le)
    if op >= 0 and cl >= 0 and ")" not in t[op:a] and "(" not in t[b:cl]:
        return op, cl + 1
    s = ls
    for m in re.finditer(r"[.!?…][\"”»)]?[ \t]+", t[ls:a]):
        s = ls + m.end()
    m = SENT_END.search(t, b, le) if b < le else None
    e = min(m.end() if m else le, le)
    while e < le and t[e] in "\"”»)":
        e += 1
    return s, e


def _note_kind(R, body):
    if R["strong"].search(body):
        return "note"
    if R["gloss"].search(body.lstrip(" \t*_")) or R["process"].search(body):
        return "gloss"
    return None


def find_notes(lang, t):
    """The model's notes in t, as (kind, start, end)."""
    R = RULES[lang]
    found = []
    for m in R["preface"].finditer(t):
        ls, le = _line(t, m.start())
        subject = re.split(r"\s*(?:se traduc|traducirse|se (?:puede|podr[ií]a) traducir|translates|(?:is|can|could|may|might|would)(?: be)? translated)",
                           m.group(0), maxsplit=1, flags=I)
        if len(subject) > 1 and subject[0].strip(" \t*_>#") and t[m.end():le].strip(" \t*_\r") and len(t) > 400:
            continue
        found.append(("preface", m.start(), m.end()))
    for m in R["preface_here"].finditer(t):
        found.append(("preface_here", m.start(), m.end()))
    for m in R["preface_line"].finditer(t):
        found.append(("preface", m.start(), m.end()))
    for m in R["note_line"].finditer(t):
        ls, le = _line(t, m.start())
        body, end = t[m.end():le], le
        if not body.strip(" \t*_\r"):
            if not re.search(r"translat|traduc|editor", m.group(0), I):
                continue
            nxt = re.match(r"(?:\n[ \t]*[^\s][^\n]*){1,10}", t[le:le + 1500])
            if nxt:
                body, end = nxt.group(0), le + nxt.end()
        if len(body) > 600 and end == le:
            continue
        kind = _note_kind(R, body)
        if kind:
            found.append((kind, ls, end))
    for m in R["note_paren"].finditer(t):
        kind = _note_kind(R, m.group(0)[1:].split(":", 1)[-1])
        if kind:
            found.append((kind, m.start(), m.end()))
    for k in ("none", "remark", "chat"):
        for m in R[k].finditer(t):
            s, e = _sentence(t, m.start(), m.end())
            found.append((k, s, e))
    found.sort(key=lambda x: (x[1], -(x[2] - x[1])))
    out = []
    for f in found:
        if out and f[1] < out[-1][2]:
            if f[2] > out[-1][2]:
                out[-1] = (out[-1][0], out[-1][1], f[2])
            continue
        out.append(f)
    return out


def strip_notes(lang, t, s):
    """t without the notes its source s does not have, and the list of what was removed
    ([] if nothing was)."""
    notes = find_notes(lang, t)
    if not notes:
        return t, []
    drop = []
    for kind in KINDS:
        mine = [n for n in notes if n[0] == kind]
        if not mine:
            continue
        theirs = [m.start() for m in SRC[kind].finditer(s)]
        if len(theirs) >= len(mine):
            continue
        keep = set()
        if theirs:
            pairs = sorted((abs(n[1] / len(t) - p / max(len(s), 1)), i, j)
                           for i, n in enumerate(mine) for j, p in enumerate(theirs))
            used_i, used_j = set(), set()
            for _, i, j in pairs:
                if i not in used_i and j not in used_j:
                    used_i.add(i); used_j.add(j); keep.add(i)
        drop += [n for i, n in enumerate(mine) if i not in keep]
    if not drop:
        return t, []
    spans = []
    for kind, a, b in drop:
        ls, le = _line(t, a)
        le = max(le, b)
        before, after = t[ls:a].strip(" \t>*#_\r"), t[b:le].strip(" \t*_:\r")
        if not before and not after:
            spans.append((ls, le, True, kind))
        elif kind.startswith("preface") and not before:
            while b < le and t[b] in " \t":
                b += 1
            spans.append((ls, b, False, kind))
        else:
            spans.append((a, b, False, kind))
    spans.sort()
    out, prev, removed = [], 0, []
    for a, b, whole, kind in spans:
        if a < prev:
            continue
        out.append(t[prev:a]); out.append("\x00" if whole else "\x01"); prev = b
        removed.append({"kind": kind, "text": t[a:b]})
    out.append(t[prev:])
    x = "".join(out)
    x = re.sub(r"[ \t]*\x01[ \t]*", "\x01", x)
    x = re.sub(r"(?<=\S)\x01(?=\S)", " ", x).replace("\x01", "")

    def join(m):
        if m.start() == 0 or m.end() == len(x):
            return ""
        n = max(m.group(1).count("\n"), m.group(2).count("\n"))
        return "\n" * min(max(n, 1), 2)
    x = re.sub(r"((?:[ \t\r]*\n)*)[ \t]*\x00(?:[ \t\r]*\n?[ \t\r]*\x00)*[ \t\r]*((?:\n[ \t\r]*)*)", join, x).strip()
    if not re.search(r"\w", x):
        if lang_of(s) == "eu" or has_basque(s):
            return t, []
        return s, removed + [{"kind": "source_kept", "text": ""}]
    if spans[0][0] == 0 and len(x) > 2 and x[0] in QUOTES and x[-1] == QUOTES[x[0]] \
            and x.count(x[0]) == (2 if x[0] == QUOTES[x[0]] else 1) and s.lstrip()[:1] not in QUOTES:
        x = x[1:-1].strip()
    if len(x) < 1000:
        paras = [p.strip() for p in re.split(r"\n\s*\n", x) if p.strip()]
        if len(paras) > 1 and len(set(paras)) == 1 and s.count(paras[0]) < len(paras):
            x = paras[0]
    return x, removed
