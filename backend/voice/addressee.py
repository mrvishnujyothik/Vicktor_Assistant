"""Was that said TO the assistant, or ABOUT him? ("Vicktor, open my project" vs "Vicktor is helping me with my project").

Deliberately small and conservative: it only calls a line a MENTION when the name is clearly used in the third person.
Anything unclear stays DIRECTED so a real call is never lost."""
import re

_N = r"(?:doom|doctor doom|dr\.? doom|vicktor|victor|viktor|vista|vickter|jarvis)"
GREET = re.compile(r"^\W*(?:hello|hallo|hi|hey|okay|ok|yo)\b\W*" + _N + r"\b", re.I)
# the name is the subject of a statement: "Vicktor is helping me", "Doom said that", "Victor always gets it wrong"
SUBJECT = re.compile(r"\b" + _N + r"\s+(?:is|was|has|had|does|doesn'?t|did|didn'?t|said|says|helped|helping|keeps|kept|always|never|seems|thinks|told|gave|got)\b", re.I)
# someone talks about using or telling him: "I told Vicktor to...", "we were talking to Doom", "a project with Vicktor"
ABOUT = re.compile(r"\b(?:i|we|he|she|they|you)\s+(?:was |were |am |have |had )?(?:told|asked|telling|asking|talking to|talk to|spoke to|speaking to|using|use|used|love|like|hate|trust)\s+" + _N + r"\b"
                   r"|\b(?:about|with|from|named|called|than)\s+" + _N + r"\b", re.I)


def classify(text: str) -> str:
    """'DIRECTED' (to him or unclear) or 'MENTION' (about him)."""
    t = re.sub(r"\s+", " ", text.strip())
    if GREET.match(t):
        return "DIRECTED"
    if re.search(_N + r"\s+(?:can|could|will|would|do|did)\s+you\b", t, re.I):
        return "DIRECTED"                                    # "Vicktor can you open it": a request, even without a comma
    if SUBJECT.search(t) or ABOUT.search(t):
        return "MENTION"
    return "DIRECTED"
