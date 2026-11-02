"""D1 deletion: detect forget / withhold / undo requests in user messages and resolve what they cover.

`detect.py` is the deterministic request detector (patterns, scope extraction, time expressions); `scope.py` holds the
TypeDB templates that resolve a request's scope inside the Add transaction and the Search-side suppression and notice
templates; `notice.py` renders the notice line from a retraction record.
"""
