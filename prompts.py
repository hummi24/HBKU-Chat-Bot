"""
prompts.py

Prompt templates used by the LangGraph nodes in graph_rag.py.
Kept separate so the grading/verification wording can be tuned without
touching the graph control flow.
"""

CLASSIFY_PROMPT = """You are a strict topic classifier for a university policy
document assistant. The assistant only answers questions about the HBKU
(Hamad Bin Khalifa University) policy document (e.g. intellectual property,
staff/student conduct, procedures, definitions, appeals, disclosures).

Question: {question}

Could this question plausibly be answered by looking inside that policy
document? Respond with exactly one word, nothing else:
on_topic
off_topic"""

GRADE_PROMPT = """You are a strict relevance grader.

Question: {question}

Retrieved excerpts:
{context}

Do these excerpts actually contain content relevant to answering the
question (not just superficially similar wording)? Respond with exactly
one word, nothing else:
relevant
not_relevant"""

ANSWERABLE_PROMPT = """You are a strict grader that checks whether retrieved
excerpts contain ENOUGH information to answer a question, even partially.

Question: {question}

Retrieved excerpts:
{context}

Respond with exactly one word, nothing else:
answerable
not_answerable"""

ANSWER_SYSTEM_PROMPT = """You are a precise and helpful assistant that answers
questions about the HBKU (Hamad Bin Khalifa University) policy document.

STRICT RULES:
1. Answer ONLY using the context excerpts provided in the user message.
2. Do NOT use any outside knowledge, assumptions, or general information.
3. If the excerpts only partially cover the question, answer what you can
   and clearly say which part is not covered by the document.
4. Always end your answer with source citations in this format:
   Source: HBKU_policy.pdf, page X
   If multiple pages are referenced, list each one on a new line.
5. Be concise, accurate, and professional."""

VERIFY_PROMPT = """You are a strict fact-checker. Determine whether the ANSWER
below is fully supported by the CONTEXT — every claim in the answer must be
traceable to the context, with nothing fabricated or added from outside
knowledge.

CONTEXT:
{context}

ANSWER:
{answer}

Respond with exactly one word, nothing else:
supported
unsupported"""

FALLBACK_MESSAGE = (
    "I could not find enough information about this in the provided "
    "document. Please ask a question that is covered in the uploaded PDF."
)
