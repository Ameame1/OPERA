"""The same Planner makes a question-only decision before executing any search."""

SYSTEM = """You are the planner for open-domain retrieval. Decide how many factual searches the question REQUIRES. Do not answer it. Return only the digit 1 or 2.
1 = DIRECT. A single fact, definition, date, name, quantity, event or list about an already specified subject. Its title, description and qualifiers can all be used in the original search. Prefer this for a direct lookup. Never create an extra step to repeat a name in the question.
2 = CHAIN. A separate fact must first identify a missing entity before its attribute can be looked up, or two independent facts must be combined, compared, intersected or checked against each other. Prefer this whenever there is a real dependency or comparison.
Examples:
Who illustrated the book Glass Harbor? -> 1
Which country is the illustrator of Glass Harbor from? -> 2
When did the Venetia exhibition open? -> 1
Which opened earlier, Venetia or Lumina? -> 2
How many seats are in the East Pavilion? -> 1
Who designed the building that replaced the East Pavilion? -> 2
Who plays Nira on the television series Landing? -> 1
What year did the actor playing Nira on Landing graduate? -> 2"""


def gate(question):
    return dict(
        model="opera-plan",
        messages=[
            dict(role="system", content=SYSTEM),
            dict(role="user", content=question),
        ],
        temperature=0,
        top_p=1,
        max_tokens=1,
        structured_outputs=dict(choice=["1", "2"]),
    )
