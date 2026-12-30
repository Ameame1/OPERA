"""Convert a dependent JSON subgoal into a query before entity substitution.

This module only consumes the generated plan. Keep opaque slots in their
original order and never operate on a predicted name or a document.
"""
import re
from collections.abc import Mapping
from dataclasses import replace

from .parser import _REF

_MARK = r"@REF[0-9]+@"
_WORD = r"(?!the\b|an?\b)[a-z][a-z'-]*"
_NOUN = rf"(?:{_WORD} ){{0,3}}{_WORD}"
_NESTED = re.compile(
    rf"\bthe (?P<kind>{_NOUN}) (?P<link>identified in|identified at|from) (?P<slot>{_MARK})"
)
_INVALID = set(
    "a an the of for about to where when how that whose who which in on by with "
    "at after before and or between from near as what into is are was were has "
    "not other same former first last only largest smallest new old most more".split()
)
_FROM = set(
    "actor actress artist author athlete band city composer country creator designer "
    "director filmmaker individual location musician painter performer person player "
    "producer screenwriter singer star team writer".split()
)
_PERSON = re.compile(
    r"the (?:spouse|wife|husband|mother|father|brother|sister|child|son|daughter|"
    r"author|founder|singer|composer|director|creator|performer|owner|president|"
    r"leader|coach|mayor|governor|head|writer|designer|producer|inventor) of\b",re.I
)
_START = re.compile(r"^(?:Identify|Find(?: out)?|Determine)\s+(.+)$", re.S)
_AUX = "is|was|are|were|has|have|had|will|can|did|does|do"
_VERBS = {
    "died": ("did", "die"), "lived": ("did", "live"),
    "married": ("did", "marry"), "worked": ("did", "work"),
    "played": ("did", "play"), "became": ("did", "become"),
    "began": ("did", "begin"), "started": ("did", "start"),
    "shares": ("does", "share"), "contains": ("does", "contain"),
    "plays": ("does", "play"), "belongs": ("does", "belong"),
    "held": ("did", "hold"), "won": ("did", "win"),
    "took": ("did", "take"), "founded": ("did", "found"),
    "received": ("did", "receive"), "opened": ("did", "open"),
    "declared": ("did", "declare"), "retired": ("did", "retire"),
    "released": ("did", "release"), "moved": ("did", "move"),
    "elected": ("did", "elect"), "served": ("did", "serve"),
    "came": ("did", "come"), "taught": ("did", "teach"),
    "reported": ("did", "report"), "ended": ("did", "end"),
    "left": ("did", "leave"),
    "announced": ("did", "announce"), "changed": ("did", "change"),
    "attended": ("did", "attend"), "joined": ("did", "join"),
}


def _wh(prefix: str, tail: str) -> str:
    inv = re.fullmatch(rf"({_MARK}) ({_AUX})(.*)", tail)
    if inv and (not inv[3] or inv[3].startswith(" ")):
        return f"{prefix} {inv[2]} {inv[1]}{inv[3]}"
    verb = re.fullmatch(rf"({_MARK}) ([a-z]+)(.*)", tail)
    if verb and verb[2] in _VERBS and (not verb[3] or verb[3].startswith(" ")):
        aux, base = _VERBS[verb[2]]
        return f"{prefix} {aux} {verb[1]} {base}{verb[3]}"
    # Use an indirect question when the subject or verb is ambiguous.
    if prefix in {"Where", "When", "Why", "In what year", "In which city",
                   "In which country", "In which state", "In which county",
                   "In which region", "In which province", "On what date"}:
        return "Find out " + prefix.lower() + " " + tail
    return prefix + " " + tail


def _question(clause: str) -> str:
    """Preserve explicit object types and temporal or geographic restrictions."""
    for relation, event in (("birthplace", "born"), ("place of birth", "born"),
                            ("place of death", "died"), ("date of birth", "born")):
        m = re.fullmatch(rf"the {relation} of ({_MARK})", clause)
        if m:
            if event == "died":
                return f"Where did {m[1]} die"
            return ("When" if relation == "date of birth" else "Where") + f" was {m[1]} born"
    typed = re.fullmatch(
        r"the (city|country|state|county|region|province|town|place|location|year|date|"
        r"month|century|day) (?:where|when|in which|on which) (.+)", clause
    )
    if typed:
        prefix = {"place":"Where","location":"Where","year":"In what year",
                  "date":"On what date","month":"In which month","day":"On what day",
                  "century":"In which century"}.get(typed[1], "In which " + typed[1])
        return _wh(prefix, typed[2])
    wh = re.fullmatch(
        r"(who|what|when|where|why|how(?: long| many| much)?|which(?: [a-z-]+){0,2}?) (.+)", clause
    )
    if wh:
        lead = wh[1].capitalize()
        obj = re.fullmatch(rf"([a-z]+) ({_MARK} .+)",wh[2])
        if obj and lead in ("Which","What"):
            return _wh(lead+" "+obj[1],obj[2])
        return _wh(lead,wh[2])
    if _PERSON.match(clause):
        return "Who is " + clause
    relation = re.fullmatch(r"the ([a-z-]+) (?:that|which|who|whose) (.+)",clause)
    if relation and " whose " not in clause:
        return _wh("Which "+relation[1],relation[2])
    if clause.startswith("the "):
        return "What is " + clause
    if clause.startswith(("a ", "an ", "another ", "other ")):
        return "What is " + clause
    return "Find " + clause


def convert(template: str, parents: Mapping[int, str]) -> str:
    """Compile one dependency-bearing subgoal, retaining exact reference tokens."""
    refs = list(_REF.finditer(template))
    if not refs or "@REF" in template or any(int(m[1]) not in parents for m in refs):
        return template
    slots = iter(range(len(refs)))
    text = _REF.sub(lambda _: f"@REF{next(slots)}@", template)

    def co_referent(m):
        kind = m["kind"]
        if set(kind.split()) & _INVALID:
            return m[0]
        if m["link"] == "from":
            n = int(m["slot"][4:-1])
            parent = parents[int(refs[n][1])].lower()
            if kind not in _FROM or not re.search(
                rf"^(?:identify|determine|find) (?:the |an? )?(?:name of the )?{re.escape(kind)}\b",parent
            ):
                return m[0]
        return m['slot']

    text = _NESTED.sub(co_referent, text)
    # If the noun was qualified, keep the modifiers and remove only the pointer.
    text = re.sub(rf"\bidentified in (?={_MARK})", "", text)
    start = _START.match(text)
    if start:
        clause = start[1].strip()
        if clause.endswith(".") and not re.search(r"(?:[A-Z]\.){2,}$",clause):
            clause = clause[:-1]
        if not clause.endswith("?") and not clause.startswith(("if ","whether ")):
            new = _question(clause)
            text = new + ("." if new.startswith("Find ") else "?")
    if re.findall(_MARK,text) != [f"@REF{i}@" for i in range(len(refs))]:
        return template
    for i,m in enumerate(refs):
        text = text.replace(f"@REF{i}@",m[0])
    return text if _REF.findall(text)==_REF.findall(template) else template


def compile_steps(steps):
    parents = {}
    output = []
    for step in steps:
        sub = step.subgoal
        if step.dependencies and {int(r) for r in _REF.findall(sub)} == set(step.dependencies):
            sub = convert(sub,parents)
        output.append(replace(step,subgoal=sub))
        parents[step.step_id] = step.subgoal
    return output
