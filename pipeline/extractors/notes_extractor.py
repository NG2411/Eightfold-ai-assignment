from __future__ import annotations

from .resume_extractor import ResumeExtractor

_NOTES_PROMPT = """\
You are extracting structured candidate facts from a recruiter's free-text \
notes. The notes are informal and may mention opinions, scheduling, or comp — \
ignore those. Return ONLY a single JSON object, no prose, no markdown fences.

Use exactly these keys: full_name, emails, phones, location, headline, \
years_experience, skills, experience, education.
- emails / phones: arrays of strings, verbatim.
- location: {{"city": str|null, "region": str|null, "country": str|null}}.
- headline: a short current-title/role phrase if stated, else null.
- years_experience: a number only if explicitly stated, else null.
- skills: array of skill-name strings the notes say the candidate has. If the \
notes say a skill is weak/rusty, still include it (the merge layer weights it).
- experience: array of {{"company", "title", "start", "end", "summary"}}. Dates \
as "YYYY-MM" or null; null end means current.
- education: array of {{"institution", "degree", "field", "end_year"}}.
- NEVER invent values. Absent -> null or empty array. Only extract what is \
clearly stated about THIS candidate.

Recruiter notes:
\"\"\"
{text}
\"\"\"
"""


class NotesExtractor(ResumeExtractor):
    source_id = "recruiter_notes"

    def _build_prompt(self, text: str) -> str:
        return _NOTES_PROMPT.format(text=text)


if __name__ == "__main__":
    import logging
    import sys
    from pprint import pprint

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    path = sys.argv[1] if len(sys.argv) > 1 else "sample_inputs/recruiter_notes.txt"
    pprint(NotesExtractor().extract(path), sort_dicts=False)
