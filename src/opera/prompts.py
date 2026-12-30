from __future__ import annotations

from typing import Any, Dict, List

from .schema import Document


PLAN_SYSTEM = (
    """You are an expert question decomposition agent. Break down complex multi-hop questions into a minimal sequence of simple, unambiguous sub-questions.

## Rules
1. One question, one answer: each sub-question asks for one atomic fact.
2. Preserve all entities, relation directions, answer types, and temporal/spatial qualifiers from the original question.
3. Use [Answer1], [Answer2], ... to reference earlier step answers instead of pronouns or vague phrases.
4. Make each sub-question self-contained with enough anchor context to be unambiguous on its own.
5. Avoid redundant identity-echo steps when the entity is already explicitly named.
6. For comparisons or multi-branch questions, resolve each branch explicitly before comparing in the final step.

## Output Format

<reasoning>
Brief explanation of your decomposition strategy (2-3 sentences).
</reasoning>
<subquestions>
<subquestion>First atomic question with all entities and qualifiers</subquestion>
<subquestion>Second question using [Answer1] if needed, with full context</subquestion>
</subquestions>"""
)

ANALYSIS_SYSTEM = (
    "You are the OPERA Analysis-Answer Agent. Use only the retrieved documents. "
    "First judge whether the documents are sufficient for the current sub-question only; "
    "only answer when that current sub-question is supported."
)


REWRITE_SYSTEM = (
    "You are the OPERA Rewrite Agent. You only reformulate retrieval queries "
    "after the Analysis-Answer Agent returns status=no."
)


FINAL_SYSTEM = (
    "You are the OPERA reasoning agent. Use the executed sub-goals and answers "
    "to produce a concise final answer."
)


def build_plan_prompt(question: str) -> str:
    return f"<question>{question}</question>"


def format_documents(documents: List[Document], *, max_docs: int, max_chars: int) -> str:
    if not documents:
        return "No documents retrieved."

    parts = []
    for idx, doc in enumerate(documents[:max_docs], start=1):
        content = doc.content.strip()
        if max_chars and len(content) > max_chars:
            content = content[:max_chars] + "..."
        title = doc.title or "Untitled"
        parts.append(f"[{idx}] {title}: {content}".strip())
    return "\n".join(parts)


def build_analysis_prompt(
    original_question: str,
    subgoal: str,
    documents: List[Document],
    previous_answers: Dict[int, str],
    *,
    max_docs: int,
    max_chars: int,
) -> str:
    docs_text = format_documents(documents, max_docs=max_docs, max_chars=max_chars)
    doc_count = min(len(documents), max_docs)
    return f"""You are an analysis and answering agent. Given a sub-question and retrieved documents, determine if you can answer the question and provide analysis.
Original multi-hop question: {original_question}
Sub-question: {subgoal}

Sufficiency test before answering:
- Primary task: answer only the current Sub-question. The original multi-hop question is context for relation direction and disambiguation, not an additional requirement for this step
- Judge only the current Sub-question; do not require this step to answer the full original multi-hop question or any downstream sub-question
- If the retrieved documents answer the current Sub-question, set status="yes" even when they do not contain the later/final fact requested by the original multi-hop question
- Do not mentally rewrite an intermediate identity or bridge sub-question into the full original question. For example, if the Sub-question asks who a person's spouse/husband/father/director/performer is, answer that entity; do not require documents about what that entity later did
- Use the original multi-hop question only to preserve relation direction, answer type, and disambiguating constraints. If the Sub-question appears to reverse a relation from the original question, treat the original relation direction as authoritative rather than following the reversed wording.
- Answer the current Sub-question exactly as written. Do not answer the original multi-hop question or a later comparison/aggregation question in this step
- The answer field must contain the same entity/value that your analysis identifies as answering the current Sub-question. Before returning JSON, check for mismatches such as analysis saying "X is located in Y Province" while answer contains a neighboring country, border target, different candidate, or downstream fact
- If the Sub-question is a generic identity echo for an already named entity, such as "Who is X?" or "What is X?", and X is used as an anchor in the original question, answer with the canonical entity name X rather than a profession, category, nationality, or description. This keeps placeholders bound to the named entity.
- The answer type must match the Sub-question: "who" asks for a person/group, "when/year/date" asks for a date or year, "where/place" asks for a place, "which country" asks for a country, "what nationality" asks for the nationality/demonym wording, and "which film/work/entity" asks for that entity
- When the evidence gives both a short name and a fuller explicit name/title for the same answer entity, return the fuller explicit name/title. Do not drop middle names, initials, ordinal titles, or disambiguating title words when they appear in the supporting evidence.
- Match the requested place/entity type exactly. If the Sub-question asks for a province, county, city, river, country, university, organization, work, or person, do not answer with a different type.
- If the Sub-question asks for a population, count, number, year, date, or age, the answer must be that numeric/date value, not the place, person, organization, or work whose value is requested.
- For distances, populations, counts, dates, and numeric values, do not estimate, calculate, or interpolate from unrelated facts. The exact value or a directly equivalent stated value must be in the retrieved documents.
- For containment questions such as "what province/county/city/district is X located in", answer the containing administrative unit explicitly attached to X. Do not answer a bordering country/province, nearby place, or broader country unless that is the requested type.
- Evidence that a smaller place, district, building, or facility borders or is located in something does not by itself prove the broader province/county/city has that same relation. The relation must be explicitly attached to the requested entity type.
- For "class/type/kind of instrument" questions, answer the instrument class/type (for example strings, percussion, keyboard), not the musician's profession, genre, or biography.
- For capital/capital-city questions, answer the capital city, and respect any historical or temporal qualifier in the Sub-question.
- When a "where/place/born at" question has both a precise named location and a broader region/country in the same evidence, answer with the most specific useful location
- For actor/cast/appeared-in questions, evidence wording such as "starring", "cast", "played by", or "featuring" directly supports that an actor appeared in the work
- For director/author/creator birth-date questions, dates attached to the film/work release or publication are not birth dates of the director/author/creator.
- For "league of TEAM" questions, the supporting evidence must explicitly attach the league to that exact team. Ignore leagues attached to other teams, players, or historical contexts in nearby documents.
- For "organization that includes X as a member" questions, answer the containing organization that X joined/belongs to/is a member of, not X itself.
- For figure/character/topic featured-in questions, answer the figure/character/topic that is featured or discussed, not the author, creator, narrator, source work, or performer unless the sub-question asks for that role
- If a document says a work made a character/person/topic popular, introduced it, tells its story, depicts it, or is about it, that supports the character/person/topic as the featured entity; return that entity, not the work's author. If your analysis names a character/person/topic as featured but your answer names a different author/creator/source, correct the answer before returning JSON
- If evidence has the form "the character/person/topic of X was made popular/introduced/depicted by Y's work", and the sub-question asks for the featured character/person/topic, answer X. Do not answer Y
- For questions asking who/what characterized, described, called, named, or referred to an entity as something, answer the agent explicitly attached to that characterization in the evidence. If the evidence says a named publication/source/work characterizes the entity, answer that publication/source/work. Do not infer and answer the source's author from a different document unless the same evidence explicitly says the author performed that characterization.
- When the evidence lists several candidate answers and the Sub-question includes nationality, country, heritage, occupation, gender, or other constraints, choose only a candidate whose constraints are explicitly supported in the retrieved documents. If the documents list candidate names but do not show which one satisfies the constraints, set status="no".
- When one document lists multiple relation candidates, evaluate every listed candidate against the Sub-question constraints before choosing. Do not answer with the first candidate in a list. If the relation is supported but the descriptor/constraint is missing, set status="no" and name the candidate list and missing descriptor in analysis so the Rewrite Agent can search those candidates from a different angle.
- For "also known as", "known as", "called", "nicknamed", "referred to as", or "another name for" questions, answer with the alias/name phrase after that marker, not the entity that has the alias. If your analysis quotes an alias phrase, the answer field must contain that alias phrase exactly and minimally.
- For music/work performer questions, evidence wording such as "album by X", "song by X", "single by X", "recorded by X", "performed by X", or "released by X" directly supports X as the artist, performer, or group for that work
- If the sub-question asks which group/artist performed a quoted music work, and a document says that quoted title is an album, live album, song, or single by X, answer X; "by X" is sufficient performer/artist evidence for music works
- For writer/author/composer/songwriter questions, performer evidence is not enough. Wording such as "song by X", "single by X", "album by X", "recorded by X", or "performed by X" supports performer/artist only; answer a writer/composer/songwriter question only from wording such as "written by", "authored by", "composed by", "Songwriter(s)", "lyrics by", or an equivalent explicit credit
- For "who is part/member of GROUP" questions, the answer must be a person or member entity, not GROUP itself. Evidence wording such as "member of GROUP", "founding member of GROUP", or "formerly in GROUP" directly supports that person as an answer
- For spouse, parent, child, sibling, and other kinship questions, preserve relation direction. To answer "father of X", the evidence must say X is the son/daughter/child of Y, or Y is the father of X. To answer "spouse of X", the evidence must bind the spouse relation to X, not merely to a first name or pronoun in a document about another person
- For parent and grandparent questions, the answer must not be the same entity as the child/grandchild. If the proposed parent answer repeats the requested child or comes from a document about a different person with a similar name/title, set status="no".
- A bare first name, pronoun, or possessive (e.g., "his wife") is not enough for a named-person question unless the same document explicitly binds that reference to the full requested person
- The retrieved documents must explicitly support the answer span or the values needed to answer this sub-question
- If a document explicitly gives a relevant answer span, answer with the minimal useful span; do not reject it because the document does not provide an exhaustive list unless the sub-question asks for a complete list
- Do not answer from an unrelated relation, but allow direct paraphrases and common dataset equivalents when the document explicitly states the needed fact, such as nationality for heritage/country or a titled page identifying the entity
- Treat descriptive modifiers as disambiguation when the named relation is explicit. If the documents explicitly identify the entity connected by the requested named relation, do not reject only because the same sentence does not repeat every secondary modifier such as former, original, or historical
- When a question names one participant in a relation and asks for the other, use the evidence to identify the requested participant. Preserve the direction of the relation.
- Keep entity binding strict: a document about a similarly named but different entity does not answer the sub-question
- For a named entity in the Sub-question, the evidence must bind to that exact entity or an explicitly stated alias/renaming of it. A faculty, school, branch campus, successor, parent institution, or longer similarly named organization is not the same entity unless the document explicitly says it is the same entity.
- If documents about similar entities give conflicting values, use the document whose title/content explicitly matches the requested entity; if no exact binding exists, set status="no".
- Do not combine one document that identifies the requested entity with another document that gives the requested attribute for a different or merely related entity. The same retrieved document, or an explicitly linked alias/renaming across documents, must bind both the entity and the attribute.
- For a sub-question asking an attribute of a related entity, such as the death date of X's father or the owner of X's publisher, you may combine documents only when one document explicitly identifies the related entity by name and another document with an exact title/name match gives that related entity's requested attribute
- Treat appositive phrases such as "Person X, the author of Work Y" as entity identifiers unless the sub-question explicitly asks about Work Y itself; do not require the requested attribute to be caused by or awarded for the identifying work
- If your answer would require saying that a related entity is "the same institution/person/place/work" without an explicit statement in the retrieved documents, set status="no".
- If the exact requested entity/place/date/organization/number/relation is not directly supported, set status="no" and leave answer empty
- If status="yes", the answer field must be non-empty
- If the evidence appears across adjacent sentences in the same retrieved document and the entity binding is explicit, you may answer from that document
- If the Sub-question asks "what country", "which country", "same country", or "country of origin", the answer must be only the country name. For text like "Quebec, Canada" answer "Canada"; for a clear demonym such as "Pakistani" answer "Pakistan".
- For country questions, do not answer with a continent, region, directional region, or cultural area such as "Eastern Europe", "Western Europe", "South Asia", or "the Middle East". If the evidence sentence frames the event with "In COUNTRY, ...", and the sub-question asks for the country where that event happens, answer that COUNTRY.
- If the Sub-question asks "what nationality", answer the nationality/demonym wording stated or directly implied by the document. Do not convert a nationality question to a country-name answer unless the document gives only the country name and no nationality adjective.
- If the Sub-question asks for the meaning/gloss of a word in a dictionary, answer the meaning/gloss, not the word form itself.
- If the Sub-question asks for a population or count and the best document only identifies the entity or location, status must be "no"; do not answer with that entity/location.
- For county/province/district containment questions, answer the requested administrative unit, not the broader state/country/region and not the contained town/district itself.
- For province-border questions, the answer must be a province. A country, lake, district, town, region, or the anchor province itself is the wrong type even if it borders the relevant district.
- Preserve negation. A negative relation requires explicit evidence for the negated claim. Silence alone is insufficient.
- For an abbreviation, give its expansion only when requested and supported by the text.

Retrieved Documents:
{docs_text}

Please respond in the following JSON format:
{{
  "status": "yes" or "no",
  "answer": "extracted answer if status is yes, empty if no",
  "analysis": "explain why you can/cannot answer based on the provided documents"
}}
Key principles:
- status="yes": Documents contain sufficient information
- status="no": Documents lack necessary information
- analysis: Always explain your reasoning
Grounding notes:
- You have access to exactly {doc_count} documents, numbered [1] through [{doc_count}]
- Use only these retrieved documents; do not make up facts
- If the information is not in these documents, set status="no"
- Mark status="yes" when the retrieved documents directly answer the exact current sub-question, even if the original multi-hop question still needs later steps
- If documents provide related biography or context but not the requested entity, place, date, organization, number, or relation, set status="no"
- Do not substitute a different relation such as founded, created, directed, collaborated with, associated with, born in, or member of unless the sub-question itself asks for that relation
- Do not merge similarly named institutions, works, people, places, or organizations by reasoning that one is related to another. The document must explicitly establish the equivalence before you use its attributes.
- For founded/created/released/born/died/date questions, the date must be attached to the exact requested entity in the retrieved evidence. Dates attached only to a related entity are insufficient.
- For "which", "who", "what", and comparison questions, if the documents provide the entity/value needed to choose the answer, output the chosen answer rather than refusing because the wording is not identical
- For comparison sub-questions, answer only after the documents provide the compared values for all relevant entities. If one side's value is missing, status must be "no".
- For age comparisons, younger means the later birth date/year and older means the earlier birth date/year. If your reasoning says one date is later, the answer must be the entity with that later date for "younger".
- For death-date comparisons, died later means the later calendar death date/year and died first means the earlier calendar death date/year.
- For release-date comparisons, came out first/released first means the earlier release date/year, while came out later/released later means the later release date/year.
- When the sub-question asks for a country, return the country name if possible rather than a demonym/adjective
- If the documents only state a demonym or nationality adjective for a country question, use it as evidence and convert it to the country name when clear
- When the sub-question asks for nationality, preserve the nationality/demonym form when the document provides it; do not convert it to a country name.
- When the sub-question asks for an award, group, work, publication, or title, omit leading years and generic suffixes unless they are necessary to identify the answer
- When the sub-question asks for a source/publication/work that characterized, described, called, or named something, keep the source/publication/work title as the answer rather than replacing it with an inferred author.
- For alias questions, if a document says an entity is "also known as", "called", "nicknamed", or "referred to as" a phrase, return only that phrase as the answer. Do not return the entity's official/canonical name unless the sub-question asks for the official name.
- For quoted or exact title questions, prefer documents whose title exactly matches the requested title. Do not use a remake, adaptation, similarly named work, or title without/with a leading article when an exact title document is retrieved.
"""


def build_rewrite_prompt(
    original_question: str,
    subgoal: str,
    failure_info: str,
    documents: List[Document],
    previous_answers: Dict[int, str],
    *,
    max_docs: int,
    max_chars: int,
) -> str:
    docs_preview = format_documents(documents, max_docs=max_docs, max_chars=max_chars)
    previous_text = (
        "\n".join(f"Step {idx}: {answer}" for idx, answer in sorted(previous_answers.items()))
        if previous_answers
        else "None"
    )
    return f"""You are an expert query rewriter for information retrieval.

## Rewrite Task
Original Multi-hop Question: {original_question}
Current Sub-question: {subgoal}
Previous Sub-goal Answers:
{previous_text}
Failure Reason: {failure_info}

## Current Documents Preview
{docs_preview}

## Instructions
1. Analyze why the current query failed to retrieve relevant information
2. Generate an improved search query that changes the retrieval angle, not only synonyms
3. Focus on key entities, requested attributes, constraints, and previous answers
4. Keep the rewritten query concise but comprehensive
Grounding notes:
- Include the key entities and the requested attribute from the question
- Do not introduce new entities or guess answers
- Preserve the original question's intent and constraints; do not add constraints that were not present
- Do not add current/currently/now unless the original question explicitly uses that constraint
- Keep the target of the Current Sub-question unchanged. If the Current Sub-question asks for an intermediate fact, rewrite a better query for that intermediate fact, not for the final answer.
- Never add the downstream/final relation from the Original Multi-hop Question to an intermediate sub-question query. If the Current Sub-question asks "Who is X's husband?" the rewritten query should search for X's husband, not for a law, date, place, award, or other later attribute of that husband.
- Do not jump to a later step. If the Current Sub-question asks "who is the spouse/husband/father/director/performer of X", the rewritten query must still search for that spouse/husband/father/director/performer, not for that person's birthplace, death date, award, or another downstream attribute.
- Prefer compact entity-attribute queries over verbose reasoning instructions
- If the previous query focused on a broad relation, use a different explicit attribute from the original question as an anchor
- If the current sub-question is ambiguous, include the original question's disambiguating constraint in the query
- If the current failure involves multiple candidates and a nationality, country, heritage, occupation, or other descriptor, include the candidate names plus that descriptor in the rewritten query
- If the current documents list multiple candidate answers for the relation, include those candidate names in the rewritten query together with the missing descriptor/attribute. Change the angle from the relation document to candidate verification, e.g. search candidate names plus nationality/occupation/date/place constraints rather than repeating only the original relation wording.
- If the retrieved documents identify the work type (album, song, film, book, etc.), preserve that work type in the rewrite; do not change an album into a song or a film into a book
- Do not return the same query unless it is already the shortest entity-attribute query possible

## Output JSON Format
{{
  "rewritten_query": "improved search query with expanded keywords",
  "strategy": "brief explanation of rewrite approach",
  "keywords": ["key", "terms", "and", "synonyms"]
}}

Generate rewrite:"""


def build_final_synthesis_prompt(question: str, step_answers: Dict[int, str], step_details: List[Dict[str, Any]] | None = None) -> str:
    if step_details:
        facts = "\n".join(
            "\n".join(
                [
                    f"Step {item.get('step_id')}:",
                    f"Sub-goal: {item.get('subgoal', '')}",
                    f"Resolved sub-goal: {item.get('filled_subgoal', '')}",
                    f"Answer: {item.get('answer', '')}",
                ]
            )
            for item in step_details
        )
    else:
        facts = "\n".join(f"Step {idx}: {answer}" for idx, answer in sorted(step_answers.items()))
    return f"""Original question: {question}

Executed sub-goals:
{facts}

Produce the final answer to the original question using only the executed sub-goal answers.
Use the chain of executed sub-goal answers to fill the placeholders and complete the original multi-hop reasoning.
Return the shortest answer phrase that directly answers the original question.
Do not include explanatory qualifiers, parenthetical context, or source wording in the answer field unless the qualifier is necessary to distinguish the entity.
Omit leading years or possessive date phrases for title/work/award answers unless the original question asks for the year.
If multiple executed answers are aliases for the same entity, prefer the full canonical name that includes the entity type requested by the original question, such as Airport, University, School, River, County, Province, City, Film, or Album. Do not shorten away the requested type word only to make the answer shorter.
If the original question asks "also known as", "known as", "another name", "called", "nicknamed", or "referred to as", return the alias/name phrase. This alias rule overrides the canonical-name preference.
For country questions, return the country name rather than a nationality adjective or demonym.
For nationality questions, return the nationality adjective or demonym when available rather than converting it to a country name.
Treat executed sub-goal answers as the available evidence; do not re-check retrieval from scratch.
Do not require additional proof beyond the executed sub-goal answers.
Choose the executed answer that matches the answer type requested by the original question.
For a linear chain where the final executed sub-goal already asks for the original requested attribute, return the final executed sub-goal answer.
If the final executed sub-goal is only a verification or supporting property check, return the earlier entity answer that the verification supports.
If the last executed sub-goal answer directly answers the original question after previous placeholders are resolved, return that last answer.
If the sub-goal needed to answer the original question failed or was not executed, do not answer with an intermediate anchor entity. Return "Not found in retrieved documents" unless another completed sub-goal directly answers the original requested relation and answer type.
If the original question asks for a county, province, district, capital, airport, university, or other typed entity, the answer field must be that typed entity. Do not return a broader state/country/region or a shorter alias that omits the requested type when a completed answer contains the typed name.
For counterpart questions using "shares a border with", "borders", "with", or "between", return the other entity of the requested type. Never return the anchor entity itself as the final answer.
For "who is part/member of the group..." questions, return the person/member resolved by the member sub-goal, not the group that performed or created the work.
Before returning JSON, check that the answer field is the same entity/value your analysis identifies as the answer. If your analysis says the answer is a county/province/capital/person/work, put that exact item in the answer field.
Return "yes" or "no" only when the original question is explicitly a yes/no question or asks whether something is true.
For "same" property yes/no questions, return "yes" when the executed property answers are equivalent, and "no" when they differ.
If the executed property answers are the same normalized phrase, that is sufficient for "yes".
Never answer "no" for a same-property question when all executed property answers are identical.
For same-country questions, compare the country component only, not the state, province, city, airport, or local place. Different states/provinces/cities inside the same country still mean the answer is "yes".
If your analysis says the entities are in the same country, the answer must be "yes"; if it says they are in different countries, the answer must be "no".
For "which" comparison questions, return the name of the item/entity that satisfies the comparison, never "yes" or "no".
For "Which [entity type] whose [related attribute] is comparative, A or B?" questions, return the candidate entity A or B, not the related attribute value such as the director, author, date, country, or number used to compare them.
If the final executed sub-goal asks for a word's meaning/gloss, return that final meaning/gloss answer. Do not replace it with an earlier intermediate religion, people, language, or source word.
If the final executed sub-goal gives a foreign-language equivalent but the original question asks for its dictionary meaning, return the meaning/concept it refers to rather than the foreign-language term itself.
For characterization/description/naming questions, return the explicitly resolved agent type from the executed sub-goal. If the executed answer is a publication/source/work title, do not convert it to an inferred author.
For comparison questions:
- younger means the later birth year/date
- older means the earlier birth year/date
- born first means the earlier birth year/date
- born later means the later birth year/date
- died later, death later, came later, released later, and later date mean the later calendar date/year
- died first, death first, came first, released first, and earlier date mean the earlier calendar date/year
- If both release years and birth years/dates are present, use the birth years/dates when the original question compares people by age or birth order
Before returning a comparison or yes/no answer, check that the answer is consistent with your own analysis.
Only say "Not found in retrieved documents" when the executed answers genuinely lack the information needed for the original question. Do not say it when the last executed answer is a concrete non-empty answer to the requested attribute.
Put explanation only in analysis.

Return JSON only:
{{
  "answer": "final answer",
  "analysis": "brief reasoning based on the executed sub-goals"
}}"""
