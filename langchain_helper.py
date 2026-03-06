import json
import os
import re

from dotenv import load_dotenv
from tavily import TavilyClient

from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv(".env")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

MEMORY_FILE = "memory_store.json"

ALLOWED_TOOLS = {
    "search_memory",
    "search_transcript",
    "search_web",
    "draft_answer",
    "finalize",
}


# -----------------------------
# MEMORY UTILITIES
# -----------------------------

def load_memory():
    if not os.path.exists(MEMORY_FILE):
        return []

    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_memory(memory):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(memory, f, indent=2, ensure_ascii=False)


def search_memory(query):
    memory = load_memory()

    if not memory:
        return []

    texts = []
    valid_memory = []

    for m in memory:
        topic = str(m.get("topic", ""))
        facts = m.get("facts", [])
        if not isinstance(facts, list):
            facts = []

        text = topic + " " + " ".join(str(x) for x in facts)
        if text.strip():
            texts.append(text)
            valid_memory.append(m)

    if not texts:
        return []

    try:
        vector = FAISS.from_texts(texts, embeddings)
        docs = vector.similarity_search(query, k=min(3, len(texts)))
    except Exception:
        return []

    results = []

    for d in docs:
        try:
            idx = texts.index(d.page_content)
            results.append(valid_memory[idx])
        except ValueError:
            continue

    return results


def store_memory(answer):
    prompt = PromptTemplate(
        input_variables=["answer"],
        template="""
Extract reusable knowledge from this answer.

Answer:
{answer}

Return JSON:

{{
 "topic":"...",
 "facts":["fact","fact"],
 "importance":0.0
}}

Rules:
- facts should be short reusable knowledge points.
- importance should be between 0.0 and 1.0.
- Do not include filler text.
"""
    )

    chain = prompt | llm

    try:
        raw = chain.invoke({"answer": answer}).content
        data = extract_json(raw)

        if not data:
            return

        if data.get("importance", 0) < 0.6:
            return

        memory = load_memory()
        memory.append(data)
        save_memory(memory)

    except Exception:
        return


# -----------------------------
# VECTOR DB
# -----------------------------

def create_vector_db_from_youtube_url(video_url):
    loader = YoutubeLoader.from_youtube_url(
        video_url,
        add_video_info=False,
        language=["en-US", "en", "id"]
    )

    transcript = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    docs = splitter.split_documents(transcript)
    db = FAISS.from_documents(docs, embeddings)

    return db


# -----------------------------
# UTILITIES
# -----------------------------

def extract_json(text):
    text = str(text or "").strip()

    if not text:
        return None

    if text.startswith("```json"):
        text = text[7:].strip()
    elif text.startswith("```"):
        text = text[3:].strip()

    if text.endswith("```"):
        text = text[:-3].strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1].strip()
        try:
            return json.loads(candidate)
        except Exception:
            pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        candidate = match.group(0).strip()
        try:
            return json.loads(candidate)
        except Exception:
            pass

    return None


def dedupe_passages(passages):
    seen = set()
    unique = []

    for p in passages:
        content = str(p.get("content", "")).strip()
        if not content:
            continue
        if content not in seen:
            seen.add(content)
            unique.append(p)

    return unique


def rank_passages(passages, query):
    keywords = str(query or "").lower().split()
    scored = []

    for p in passages:
        text = str(p.get("content", "")).lower()
        score = sum(1 for k in keywords if k in text)
        scored.append((score, p))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in scored]


def is_resource_request(query: str) -> bool:
    q = str(query or "").lower()

    signals = [
        "resource", "resources", "learn more", "read more", "references",
        "recommendations", "recommend", "where can i learn", "further reading",
        "more topics", "more about that", "sources", "docs", "documentation",
        "articles", "papers", "books", "videos", "lectures", "materials",
        "referensi", "sumber", "bacaan", "materi", "belajar lebih lanjut",
        "rekomendasi", "resource for more"
    ]

    return any(s in q for s in signals)


def clean_follow_up_items(follow_up):
    if not isinstance(follow_up, list):
        return []

    cleaned = []

    for item in follow_up:
        if not isinstance(item, dict):
            continue

        question = str(item.get("question", "")).strip()
        why = str(item.get("why", "")).strip()

        bad_question = question.lower() in {
            "question", "example", "placeholder", "suggestion", "optional"
        }
        bad_why = why.lower() in {
            "why", "reason", "example", "placeholder", "optional"
        }

        if bad_question or not question:
            continue

        if bad_why:
            why = ""

        cleaned.append({
            "question": question,
            "why": why
        })

    return cleaned


def initialize_state(query):
    return {
        "query": query,

        # planning
        "plan": None,
        "goal": "",
        "task_type": "general",
        "exploration_angles": [],

        # conversation context
        "chat_history": [],

        # action/controller state
        "action_plan": [],
        "action_history": [],
        "observations": [],
        "current_step": 0,

        # retrieval artifacts
        "subqueries": [],
        "used_subqueries": [],
        "retrieved_passages": [],
        "memory_hits": [],
        "web_results": [],

        # outputs
        "draft": None,
        "final": None
    }

def log_observation(state, tool_name, summary, extra=None):
    if "observations" not in state or not isinstance(state["observations"], list):
        state["observations"] = []

    entry = {
        "tool": tool_name,
        "summary": summary
    }

    if extra is not None:
        entry["extra"] = extra

    state["observations"].append(entry)
    return state


def coerce_raw_text_answer(raw) -> str:
    text = str(raw or "").strip()

    if not text:
        return ""

    if text.startswith("```json"):
        text = text[7:].strip()
    elif text.startswith("```"):
        text = text[3:].strip()

    if text.endswith("```"):
        text = text[:-3].strip()

    return text


def split_into_paragraphs(text: str):
    if not text:
        return []

    text = text.replace("\r\n", "\n").strip()
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]

    if len(parts) <= 1:
        sentences = re.split(r'(?<=[.!?])\s+', text)

        chunks = []
        chunk = []

        for s in sentences:
            if not s.strip():
                continue

            chunk.append(s)

            if len(chunk) >= 3:
                chunks.append(" ".join(chunk))
                chunk = []

        if chunk:
            chunks.append(" ".join(chunk))

        parts = chunks

    return parts


def enforce_paragraph_count(paragraphs, query):
    import re

    q = str(query or "").lower()

    word_to_num = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8,
        "satu": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5,
        "enam": 6, "tujuh": 7, "delapan": 8
    }

    target = None

    digit_match = re.search(r'\b(\d+)\s*(?:long\s*)?paragraphs?\b', q)
    if digit_match:
        try:
            target = int(digit_match.group(1))
        except Exception:
            target = None

    if target is None:
        for word, num in word_to_num.items():
            if re.search(rf'\b{re.escape(word)}\s+(?:long\s*)?paragraphs?\b', q):
                target = num
                break

    if target is None:
        return paragraphs

    if not paragraphs:
        return paragraphs

    if len(paragraphs) >= target:
        return paragraphs[:target]

    while len(paragraphs) < target:
        paragraphs.append(paragraphs[-1])

    return paragraphs


def infer_requested_resource_count(query: str, default: int = 5, max_count: int = 8) -> int:
    q = str(query or "").lower()

    digit_match = re.search(r"\b(\d+)\b", q)
    if digit_match:
        try:
            n = int(digit_match.group(1))
            return max(1, min(n, max_count))
        except Exception:
            pass

    word_to_num = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8,
        "satu": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5,
        "enam": 6, "tujuh": 7, "delapan": 8
    }

    for word, num in word_to_num.items():
        if re.search(rf"\b{re.escape(word)}\b", q):
            return min(num, max_count)

    return default


def normalize_web_results_for_recommendations(web_results):
    if not isinstance(web_results, list):
        return []

    cleaned = []
    seen = set()

    banned_title_fragments = [
        "google books",
        "google buku",
        "google book"
    ]

    banned_url_fragments = [
        "books.google.",
    ]

    for r in web_results:
        if not isinstance(r, dict):
            continue

        title = str(r.get("title", "")).strip()
        href = str(r.get("href", "")).strip()
        body = str(r.get("body", "")).strip()

        if not title or not href:
            continue

        lower_title = title.lower()
        lower_href = href.lower()

        if any(x in lower_title for x in banned_title_fragments):
            continue
        if any(x in lower_href for x in banned_url_fragments):
            continue

        key = (title.lower(), href.lower())
        if key in seen:
            continue
        seen.add(key)

        cleaned.append({
            "title": title,
            "href": href,
            "body": body
        })

    return cleaned


def get_resource_heading(query: str):
    return "Suggested Resources"


# -----------------------------
# ACTION PLANNING
# -----------------------------

def sanitize_planner_actions(actions, query, task_type="general"):
    if not isinstance(actions, list):
        actions = []

    cleaned = []

    for action in actions:
        if not isinstance(action, dict):
            continue

        tool = str(action.get("tool", "")).strip()
        reason = str(action.get("reason", "")).strip()
        subqueries = action.get("subqueries", [])

        if tool not in ALLOWED_TOOLS:
            continue

        if not isinstance(subqueries, list):
            subqueries = []

        subqueries = [str(q).strip() for q in subqueries if str(q).strip()]

        if tool in {"search_transcript", "search_web"} and not subqueries:
            subqueries = [query]

        cleaned.append({
            "tool": tool,
            "reason": reason,
            "subqueries": subqueries
        })

    if not cleaned:
        if task_type == "resource_request":
            cleaned = [
                {
                    "tool": "search_transcript",
                    "reason": "Understand the video topic before recommending resources.",
                    "subqueries": [query]
                },
                {
                    "tool": "search_web",
                    "reason": "Find external resources related to the video topic.",
                    "subqueries": [query]
                },
                {
                    "tool": "draft_answer",
                    "reason": "Write the final answer using transcript and web evidence.",
                    "subqueries": []
                },
                {
                    "tool": "finalize",
                    "reason": "Return the final response.",
                    "subqueries": []
                }
            ]
        else:
            cleaned = [
                {
                    "tool": "search_transcript",
                    "reason": "Understand the video content.",
                    "subqueries": [query]
                },
                {
                    "tool": "draft_answer",
                    "reason": "Write the final answer from transcript evidence.",
                    "subqueries": []
                },
                {
                    "tool": "finalize",
                    "reason": "Return the final response.",
                    "subqueries": []
                }
            ]

    tools = [a["tool"] for a in cleaned]

    if "draft_answer" not in tools:
        cleaned.append({
            "tool": "draft_answer",
            "reason": "Write the final answer.",
            "subqueries": []
        })

    if "finalize" not in [a["tool"] for a in cleaned]:
        cleaned.append({
            "tool": "finalize",
            "reason": "Return the final response.",
            "subqueries": []
        })

    return cleaned


def action_plan(state):
    query = state["query"]

    prompt = PromptTemplate(
        input_variables=["query"],
        template="""
You are planning the next actions for a bounded research agent.

User question:
{query}

Available tools:
- search_memory
- search_transcript
- search_web
- draft_answer
- finalize

Rules:
- Return JSON only.
- Do NOT return markdown.
- Do NOT return code fences.
- Do NOT return "blocks" or "follow_up".
- "task_type" must be exactly one of:
  "general", "explanation", or "resource_request"
- If the user asks for recommendations, references, materials, resources, books, articles, or further reading, use task_type = "resource_request".
- For normal summary/explanation questions, use task_type = "explanation" or "general".
- Use search_transcript first to understand the video.
- For resource_request, prefer this order:
  search_transcript -> search_web -> draft_answer -> finalize
- For non-resource requests, prefer:
  search_transcript -> draft_answer -> finalize
- Subqueries must be real natural-language searches, not placeholders like:
  "video_topic", "main topic", "[topic]", "topic of the video"

Return exactly this JSON schema:

{{
  "goal": "short goal",
  "task_type": "general",
  "exploration_angles": ["angle 1", "angle 2"],
  "actions": [
    {{
      "tool": "search_transcript",
      "reason": "why",
      "subqueries": ["real search query"]
    }}
  ]
}}
"""
    )

    chain = prompt | llm

    try:
        raw = chain.invoke({"query": query}).content
    except Exception:
        raw = ""

    plan = extract_json(raw)

    if not isinstance(plan, dict):
        plan = {}

    goal = str(plan.get("goal", "")).strip() or query

    task_type = str(plan.get("task_type", "general")).strip().lower()
    if task_type not in {"general", "explanation", "resource_request"}:
        if is_resource_request(query):
            task_type = "resource_request"
        else:
            task_type = "general"

    exploration_angles = plan.get("exploration_angles", [])
    if not isinstance(exploration_angles, list):
        exploration_angles = []
    exploration_angles = [str(x).strip() for x in exploration_angles if str(x).strip()]

    actions = sanitize_planner_actions(
        plan.get("actions", []),
        query=query,
        task_type=task_type
    )

    state["goal"] = goal
    state["task_type"] = task_type
    state["exploration_angles"] = exploration_angles
    state["action_plan"] = actions

    state["plan"] = {
        "goal": goal,
        "task_type": task_type,
        "exploration_angles": exploration_angles,
        "actions": actions
    }

    return log_observation(
        state,
        "plan",
        f"Planned {len(actions)} actions.",
        {
            "plan": {
                "goal": goal,
                "task_type": task_type,
                "exploration_angles": exploration_angles,
                "actions": actions
            }
        }
    )


# -----------------------------
# WEB QUERY HELPERS
# -----------------------------

def build_web_queries_from_state(state, fallback_queries=None):
    fallback_queries = fallback_queries or []

    transcript_context = "\n\n".join(
        [
            str(p.get("content", "")).strip()
            for p in state.get("retrieved_passages", [])[:5]
            if str(p.get("content", "")).strip()
        ]
    ).strip()

    prompt = PromptTemplate(
        input_variables=["user_query", "task_type", "transcript_context", "fallback_queries"],
        template="""
You are generating web search queries for a research agent.

User query:
{user_query}

Task type:
{task_type}

Transcript context:
{transcript_context}

Planner's fallback web queries:
{fallback_queries}

Return JSON only:

{{
  "queries": [
    "query 1",
    "query 2",
    "query 3"
  ]
}}

Rules:
- Generate 2 to 4 REAL web search queries.
- Queries must be specific and natural.
- Use the transcript context to identify the actual topic.
- NEVER use placeholders like:
  "the topic of the video"
  "main topic"
  "[main topic]"
  "topic of the video"
- If the user asked for recommendations, prefer queries for:
  books, articles, guides, lectures, references, beginner resources, or documentation.
- Keep each query concise but specific.
- Return JSON only.
"""
    )

    banned_fragments = [
        "topic of the video",
        "main topic",
        "[main topic]",
        "[topic]",
        "the topic of the video"
    ]

    try:
        raw = (prompt | llm).invoke({
            "user_query": state.get("query", ""),
            "task_type": state.get("task_type", "general"),
            "transcript_context": transcript_context,
            "fallback_queries": "\n".join(
                str(q).strip() for q in fallback_queries if str(q).strip()
            )
        }).content

        parsed = extract_json(raw)

        queries = []
        if isinstance(parsed, dict):
            queries = parsed.get("queries", [])

        if not isinstance(queries, list):
            queries = []

        cleaned = []
        seen = set()

        for q in queries:
            q = str(q).strip()
            if not q:
                continue

            lower_q = q.lower()
            if any(b in lower_q for b in banned_fragments):
                continue

            if lower_q in seen:
                continue
            seen.add(lower_q)
            cleaned.append(q)

        if cleaned:
            return cleaned[:4]

    except Exception:
        pass

    safe_fallbacks = []
    seen = set()

    for q in fallback_queries:
        q = str(q).strip()
        if not q:
            continue

        lower_q = q.lower()
        if any(b in lower_q for b in banned_fragments):
            continue

        if lower_q in seen:
            continue
        seen.add(lower_q)
        safe_fallbacks.append(q)

    if safe_fallbacks:
        return safe_fallbacks[:4]

    user_query = str(state.get("query", "")).strip()
    if user_query:
        return [user_query]

    return []


def llm_extract_search_terms(query, retrieved_passages, max_terms=8):
    transcript_text = " ".join(
        [
            str(p.get("content", "")).strip()
            for p in (retrieved_passages or [])[:6]
            if str(p.get("content", "")).strip()
        ]
    )

    prompt = PromptTemplate(
        input_variables=["query", "transcript_text", "max_terms"],
        template="""
You are extracting search keywords for web search.

User query:
{query}

Transcript excerpts:
{transcript_text}

Return JSON only in this format:
{{
  "keywords": ["term1", "term2", "term3"]
}}

Rules:
- Detect the language automatically from the input.
- Focus on topic-specific terms only.
- Exclude generic request words like "summarize", "recommend", "video", "explain", "please", unless they are actually part of the topic.
- Keep original language terms when useful.
- If mixed language is used, keep the most topic-relevant terms regardless of language.
- Prefer short phrases over isolated words when that better captures the topic.
- Return at most {max_terms} keywords.
- Return JSON only.
"""
    )

    try:
        raw = (prompt | llm).invoke({
            "query": str(query or "").strip(),
            "transcript_text": transcript_text,
            "max_terms": max_terms
        }).content

        parsed = extract_json(raw)
        if isinstance(parsed, dict):
            keywords = parsed.get("keywords", [])
            if isinstance(keywords, list):
                cleaned = []
                seen = set()

                for x in keywords:
                    term = str(x).strip()
                    if not term:
                        continue

                    k = term.lower()
                    if k in seen:
                        continue
                    seen.add(k)
                    cleaned.append(term)

                return cleaned[:max_terms]
    except Exception:
        pass

    return []


# -----------------------------
# TOOLS
# -----------------------------

def tool_search_memory(state):
    hits = search_memory(state["query"])
    state["memory_hits"] = hits

    summary = f"Retrieved {len(hits)} memory hit(s)."
    return log_observation(
        state,
        "search_memory",
        summary,
        {"memory_topics": [m.get("topic", "") for m in hits]}
    )


def tool_search_transcript(state, db, subqueries):
    if not isinstance(subqueries, list) or not subqueries:
        subqueries = [state["query"]]

    all_passages = state["retrieved_passages"][:]
    used_now = []

    for query in subqueries:
        q = str(query).strip()
        if not q:
            continue

        search_query = f"""
User question:
{state["query"]}

Search focus:
{q}
"""

        try:
            docs = db.similarity_search(search_query, k=3)
        except Exception:
            docs = []

        passages = []

        for doc in docs:
            passages.append({
                "query": q,
                "content": doc.page_content
            })

        used_now.append(q)
        all_passages.extend(passages)

    state["used_subqueries"].extend(used_now)
    state["subqueries"].extend(used_now)
    state["retrieved_passages"] = dedupe_passages(all_passages)
    state["retrieved_passages"] = rank_passages(
        state["retrieved_passages"],
        state["query"]
    )

    summary = (
        f"Ran {len(used_now)} transcript subquery(s) and kept "
        f"{len(state['retrieved_passages'])} unique ranked passage(s)."
    )

    return log_observation(
        state,
        "search_transcript",
        summary,
        {"subqueries": used_now}
    )


def tool_search_web(state, subqueries=None):
    subqueries = subqueries or []

    try:
        def _normalize_query(q: str) -> str:
            q = str(q or "").strip()
            q = re.sub(r"\s+", " ", q)
            return q

        def _build_fallback_query_ladder(state, original_queries, llm_terms):
            ladder = []
            seen = set()

            def add(q):
                q = _normalize_query(q)
                if not q:
                    return
                k = q.lower()
                if k in seen:
                    return
                seen.add(k)
                ladder.append(q)

            for q in original_queries or []:
                add(q)

            user_query = str(state.get("query", "")).strip()
            add(user_query)

            for n in [6, 5, 4, 3, 2]:
                if len(llm_terms) >= n:
                    add(" ".join(llm_terms[:n]))

            if llm_terms:
                add(" ".join(llm_terms[:3]))
                add(" ".join(llm_terms[:2]))

            return ladder[:10]

        def _run_tavily_queries(query_list):
            collected = []
            used_queries = []
            search_errors = []

            for q in query_list:
                q = _normalize_query(q)
                if not q:
                    continue

                used_queries.append(q)

                try:
                    response = tavily_client.search(
                        query=q,
                        max_results=8,
                        include_answer=False,
                        include_raw_content=False,
                    )

                    results_for_query = response.get("results", [])
                    if not isinstance(results_for_query, list):
                        results_for_query = []

                    for r in results_for_query:
                        collected.append({
                            "query": q,
                            "title": str(r.get("title", "")).strip(),
                            "href": str(r.get("url", "")).strip(),
                            "body": str(r.get("content", "")).strip(),
                        })
                except Exception as e:
                    search_errors.append(f"{q}: {e}")

            return collected, used_queries, search_errors

        actual_queries = build_web_queries_from_state(state, subqueries)

        llm_terms = llm_extract_search_terms(
            query=str(state.get("query", "")).strip(),
            retrieved_passages=state.get("retrieved_passages", []),
            max_terms=8
        )

        query_ladder = _build_fallback_query_ladder(state, actual_queries, llm_terms)

        raw_results, used_queries, search_errors = _run_tavily_queries(query_ladder)

        seen = set()
        deduped = []

        for r in raw_results:
            title = str(r.get("title", "")).strip()
            href = str(r.get("href", "")).strip()

            if not title or not href:
                continue

            key = (title.lower(), href.lower())
            if key in seen:
                continue

            seen.add(key)
            deduped.append(r)

        topic_keywords = {str(x).lower() for x in llm_terms if str(x).strip()}

        scored = []

        for r in deduped:
            title = str(r.get("title", "")).lower()
            body = str(r.get("body", "")).lower()
            href = str(r.get("href", "")).lower()
            text = f"{title} {body} {href}"

            keyword_hits = sum(1 for k in topic_keywords if k in text)

            score = keyword_hits * 2

            if len(title.split()) >= 4:
                score += 1

            if keyword_hits >= 2:
                score += 2
            elif keyword_hits == 1:
                score += 1

            # soft preference for technical/documentation-ish sources
            if any(x in href for x in ["github.com", "docs.", "arxiv.org", "medium.com", "substack.com"]):
                score += 1

            item = dict(r)
            item["relevance_score"] = score
            scored.append(item)

        scored.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)

        final_results = scored[:10] if scored else deduped[:8]

        state["web_results"] = final_results

        return log_observation(
            state,
            "search_web",
            f"Retrieved {len(final_results)} web search result(s).",
            {
                "queries": used_queries,
                "query_ladder": query_ladder,
                "raw_result_count": len(raw_results),
                "deduped_result_count": len(deduped),
                "final_result_count": len(final_results),
                "search_errors": search_errors,
                "results": final_results,
            }
        )

    except Exception as e:
        state["web_results"] = []
        return log_observation(
            state,
            "search_web",
            f"Web search failed: {e}",
            {
                "queries": subqueries,
                "query_ladder": [],
                "raw_result_count": 0,
                "deduped_result_count": 0,
                "final_result_count": 0,
                "search_errors": [str(e)],
                "results": [],
            }
        )


def format_recent_chat_history(chat_history, max_turns=3):
    if not isinstance(chat_history, list):
        return ""

    recent = chat_history[-max_turns:]
    parts = []

    for turn in recent:
        if not isinstance(turn, dict):
            continue

        user_text = str(turn.get("user", "")).strip()
        assistant = turn.get("assistant", {})
        assistant_text = ""

        if isinstance(assistant, dict):
            blocks = assistant.get("blocks", [])
            if isinstance(blocks, list):
                block_texts = []

                for b in blocks:
                    if not isinstance(b, dict):
                        continue

                    heading = str(b.get("heading", "")).strip()
                    content = str(b.get("content", "")).strip()
                    items = b.get("items", [])

                    if heading:
                        block_texts.append(f"{heading}:")
                    if content:
                        block_texts.append(content)

                    if isinstance(items, list):
                        for item in items:
                            item = str(item).strip()
                            if item:
                                block_texts.append(f"- {item}")

                assistant_text = "\n".join(block_texts).strip()

        if user_text:
            parts.append(f"User: {user_text}")
        if assistant_text:
            parts.append(f"Assistant: {assistant_text}")

    return "\n\n".join(parts).strip()


# -----------------------------
# DRAFTING
# -----------------------------

def action_draft(state):
    passages_list = state.get("retrieved_passages", [])[:8]
    passages = "\n\n".join(
        [str(p.get("content", "")).strip() for p in passages_list if str(p.get("content", "")).strip()]
    )

    memory = "\n".join(
        [
            "• " + str(m.get("topic", "")) + ": " + ", ".join(str(x) for x in m.get("facts", []))
            for m in state.get("memory_hits", [])
        ]
    )

    web_results = normalize_web_results_for_recommendations(
        state.get("web_results", [])
    )

    web_text = "\n".join(
        [
            f"{idx+1}. {r.get('title','')} — {r.get('body','')} ({r.get('href','')})"
            for idx, r in enumerate(web_results[:8])
        ]
    )

    exploration_angles = state.get("exploration_angles", [])
    exploration_text = "\n".join([f"- {a}" for a in exploration_angles])

    chat_history_text = format_recent_chat_history(
        state.get("chat_history", []),
        max_turns=3
    )

    task_type = state.get("task_type", "general")
    query = state.get("query", "")
    requested_count = infer_requested_resource_count(query, default=5, max_count=8)

    # -----------------------------
    # RESOURCE REQUEST PATH
    # -----------------------------
    if task_type == "resource_request":
        prompt = PromptTemplate(
            input_variables=[
                "query",
                "passages",
                "memory",
                "web_text",
                "exploration_text",
                "requested_count"
            ],
            template="""
You are helping answer a question about a YouTube video.

User question:
{query}

Transcript passages:
{passages}

Relevant memory:
{memory}

Web search results:
{web_text}

Possible exploration directions:
{exploration_text}

Return JSON only:

{{
  "summary": "short but useful summary of the video topic",
  "resources": [
    {{
      "title": "resource title",
      "url": "resource url",
      "why": "short reason why this resource is relevant"
    }}
  ],
  "follow_up": []
}}

Rules:
- The user asked for resource recommendations.
- First summarize the video briefly.
- Then provide up to {requested_count} ACTUAL reading/resource recommendations.
- Use the provided web search results as the main source for recommendations.
- DO NOT invent books, articles, websites, or URLs that are not present in the web search results.
- Prefer results with clear titles and real article/book/resource pages.
- If there are fewer than {requested_count} good results, return fewer honestly.
- Keep "why" short and concrete.
- Keep "follow_up" empty unless absolutely necessary.
- Return JSON only.
"""
        )

        chain = prompt | llm

        try:
            raw = chain.invoke({
                "query": query,
                "passages": passages,
                "memory": memory,
                "web_text": web_text,
                "exploration_text": exploration_text,
                "requested_count": requested_count
            }).content
        except Exception:
            raw = ""

        parsed = extract_json(raw)
        summary = ""
        resources = []

        if isinstance(parsed, dict):
            summary = str(parsed.get("summary", "")).strip()
            resources = parsed.get("resources", [])
            if not isinstance(resources, list):
                resources = []

        available_urls = {
            str(r.get("href", "")).strip()
            for r in web_results
            if str(r.get("href", "")).strip()
        }

        cleaned_resources = []
        seen = set()

        for item in resources:
            if not isinstance(item, dict):
                continue

            title = str(item.get("title", "")).strip()
            url = str(item.get("url", "")).strip()
            why = str(item.get("why", "")).strip()

            if not title or not url:
                continue

            if url not in available_urls:
                continue

            key = (title.lower(), url.lower())
            if key in seen:
                continue
            seen.add(key)

            cleaned_resources.append({
                "title": title,
                "url": url,
                "why": why
            })

        if not cleaned_resources and web_results:
            for r in web_results[:requested_count]:
                title = str(r.get("title", "")).strip()
                url = str(r.get("href", "")).strip()
                why = str(r.get("body", "")).strip()[:180]

                if not title or not url:
                    continue

                key = (title.lower(), url.lower())
                if key in seen:
                    continue
                seen.add(key)

                cleaned_resources.append({
                    "title": title,
                    "url": url,
                    "why": why
                })

        if not summary:
            raw_text = coerce_raw_text_answer(raw).strip()
            if raw_text and not raw_text.startswith("{"):
                summary = raw_text
            elif passages:
                summary_prompt = PromptTemplate(
                    input_variables=["query", "passages"],
                    template="""
You are summarizing a YouTube video based only on transcript excerpts.

User question:
{query}

Transcript excerpts:
{passages}

Write one short but useful paragraph summarizing the video's actual topic and main message.
Do not mention that this is based on excerpts.
"""
                )
                try:
                    summary = (summary_prompt | llm).invoke({
                        "query": query,
                        "passages": passages
                    }).content.strip()
                except Exception:
                    summary = ""
            else:
                summary = ""

        if not summary:
            summary = "This video discusses its main topic through the transcript excerpts that were retrieved."

        summary_block = {
            "type": "paragraph",
            "heading": "Summary",
            "content": summary,
            "items": []
        }

        resource_items = []
        for r in cleaned_resources[:requested_count]:
            title = str(r.get("title", "")).strip()
            url = str(r.get("url", "")).strip()
            why = str(r.get("why", "")).strip()

            if not title or not url:
                continue

            line = f"[{title}]({url})"
            if why:
                line += f" — {why}"

            resource_items.append(line)

        blocks = [summary_block]

        if resource_items:
            blocks.append({
                "type": "bullets",
                "heading": get_resource_heading(query),
                "content": "",
                "items": resource_items
            })
        else:
            blocks.append({
                "type": "paragraph",
                "heading": get_resource_heading(query),
                "content": "I couldn't find strong enough external reading recommendations from the available web search results.",
                "items": []
            })

        state["draft"] = {
            "blocks": blocks,
            "follow_up": []
        }

        return log_observation(
            state,
            "draft_answer",
            f"Drafted resource answer with {len(blocks)} block(s) and {len(resource_items)} resource item(s)."
        )

    # -----------------------------
    # NON-RESOURCE REQUEST PATH
    # -----------------------------
    prompt = PromptTemplate(
        input_variables=[
            "query",
            "passages",
            "memory",
            "web_text",
            "exploration_text",
            "chat_history_text",
            "task_type"
        ],
        template="""
You are helping answer a question about a YouTube video.

User question:
{query}

Task type:
{task_type}

Transcript passages:
{passages}

Relevant memory:
{memory}

Web search results:
{web_text}

Possible exploration directions:
{exploration_text}

Recent conversation:
{chat_history_text}

Return JSON only:

{{
  "answer": "clear helpful answer to the user",
  "follow_up": []
}}

Rules:
- Use transcript information primarily.
- Answer in the same language as the user question.
- If the user asks for several paragraphs, actually write several paragraphs.
- If the user asks for a long explanation, make it detailed and substantial.
- If the user asks for a numbered amount (for example five questions), satisfy that count when possible.
- If the user refers to previously listed questions, items, or points, use the recent conversation to resolve those references.
- If the user says things like "answer each one", "the questions you just listed", or "the points above", do not invent a new question. Answer the previously listed items.
- If the user asks for multiple long paragraphs, make each paragraph focus on a different aspect and avoid repeating the same main claim across paragraphs.
- Keep follow_up empty unless truly useful.
- Return JSON only.
"""
    )

    chain = prompt | llm

    try:
        raw = chain.invoke({
            "query": query,
            "passages": passages,
            "memory": memory,
            "web_text": web_text,
            "exploration_text": exploration_text,
            "task_type": task_type,
            "chat_history_text": chat_history_text,
        }).content
    except Exception:
        raw = ""

    parsed = extract_json(raw)

    answer_text = ""
    followups = []

    if isinstance(parsed, dict) and "answer" in parsed:
        answer_text = str(parsed.get("answer", "")).strip()
        followups = clean_follow_up_items(parsed.get("follow_up", []))

    if not answer_text:
        raw_text = coerce_raw_text_answer(raw).strip()

        if raw_text:
            if raw_text.startswith("{") and '"answer"' in raw_text:
                parsed_again = extract_json(raw_text)
                if isinstance(parsed_again, dict) and "answer" in parsed_again:
                    answer_text = str(parsed_again.get("answer", "")).strip()
                    followups = clean_follow_up_items(parsed_again.get("follow_up", []))

            if not answer_text and '"answer"' in raw_text and "{" in raw_text:
                json_start = raw_text.find("{")
                prose_part = raw_text[:json_start].strip()

                parsed_again = extract_json(raw_text[json_start:])
                if isinstance(parsed_again, dict) and "answer" in parsed_again:
                    extracted_answer = str(parsed_again.get("answer", "")).strip()
                    answer_text = extracted_answer or prose_part
                    followups = clean_follow_up_items(parsed_again.get("follow_up", []))
                elif prose_part:
                    answer_text = prose_part

            if not answer_text and not raw_text.startswith("{"):
                answer_text = raw_text

    if answer_text and '"answer"' in answer_text and "{" in answer_text:
        json_start = answer_text.find("{")
        prose_part = answer_text[:json_start].strip()
        parsed_again = extract_json(answer_text[json_start:])

        if isinstance(parsed_again, dict) and "answer" in parsed_again:
            extracted_answer = str(parsed_again.get("answer", "")).strip()
            answer_text = extracted_answer or prose_part
            followups = clean_follow_up_items(parsed_again.get("follow_up", []))
        elif prose_part:
            answer_text = prose_part

    # fallback 2: ask for direct prose from transcript passages
    if not answer_text and passages:
        fallback_prompt = PromptTemplate(
            input_variables=["query", "passages"],
            template="""
You are answering a question about a YouTube video using transcript excerpts only.

User question:
{query}

Transcript excerpts:
{passages}

Instructions:
- Answer in the same language as the user question.
- Be direct, clear, and helpful.
- If the user asks for a specific number of paragraphs, write exactly that number of paragraphs.
- If the user asks for long paragraphs, make each paragraph substantial.
- If the user asks for a specific number of questions, write exactly that number of questions.
- If the user asks for a summary, provide a concise but informative summary.
- Do not mention missing structure, JSON, formatting, or limitations unless absolutely necessary.
- Do not say things like "Here are three paragraphs" unless the user explicitly asks for that style.
"""
        )
        try:
            answer_text = (fallback_prompt | llm).invoke({
                "query": query,
                "passages": passages
            }).content.strip()
        except Exception:
            answer_text = ""

    # fallback 3: deterministic manual fallback from retrieved passages
    if not answer_text:
        excerpt_texts = [
            str(p.get("content", "")).strip()
            for p in passages_list[:3]
            if str(p.get("content", "")).strip()
        ]

        if excerpt_texts:
            cleaned_excerpts = []
            for t in excerpt_texts:
                t = " ".join(t.split())
                if len(t) > 700:
                    t = t[:700].rstrip() + "..."
                cleaned_excerpts.append(t)

            temp_paragraphs = cleaned_excerpts[:]
            temp_paragraphs = enforce_paragraph_count(temp_paragraphs, query)

            if temp_paragraphs:
                answer_text = "\n\n".join(temp_paragraphs)
            else:
                answer_text = " ".join(cleaned_excerpts[:3])
        else:
            answer_text = "I couldn't find enough transcript content to produce a solid explanation."

    paragraphs = split_into_paragraphs(answer_text)
    paragraphs = enforce_paragraph_count(paragraphs, query)

    if not paragraphs:
        paragraphs = [answer_text]

    blocks = []
    for p in paragraphs:
        p = str(p).strip()
        if not p:
            continue
        blocks.append({
            "type": "paragraph",
            "heading": "",
            "content": p,
            "items": []
        })

    if not blocks:
        blocks = [{
            "type": "paragraph",
            "heading": "",
            "content": "I couldn't find enough transcript content to produce a solid explanation.",
            "items": []
        }]

    state["draft"] = {
        "blocks": blocks,
        "follow_up": clean_follow_up_items(followups)
    }

    return log_observation(
        state,
        "draft_answer",
        f"Drafted answer with {len(blocks)} block(s) and {len(state['draft']['follow_up'])} follow-up item(s)."
    )


# -----------------------------
# FINALIZATION
# -----------------------------

def finalize(state):
    if state["draft"]:
        state["final"] = state["draft"]

    if state["final"] is None:
        state["final"] = {
            "blocks": [
                {
                    "type": "paragraph",
                    "heading": "Response",
                    "content": "The agent could not produce structured output.",
                    "items": []
                }
            ],
            "follow_up": []
        }

    final_blocks = state["final"].get("blocks", [])
    if not isinstance(final_blocks, list):
        final_blocks = []

    cleaned_blocks = []
    for block in final_blocks:
        if not isinstance(block, dict):
            continue

        cleaned_blocks.append({
            "type": str(block.get("type", "paragraph")).strip() or "paragraph",
            "heading": str(block.get("heading", "")).strip(),
            "content": str(block.get("content", "")).strip(),
            "items": block.get("items", []) if isinstance(block.get("items", []), list) else []
        })

    state["final"]["blocks"] = cleaned_blocks
    state["final"]["follow_up"] = clean_follow_up_items(state["final"].get("follow_up", []))

    try:
        store_memory(json.dumps(state["final"], ensure_ascii=False))
    except Exception:
        pass

    return log_observation(
        state,
        "finalize",
        "Final response is ready."
    )


# -----------------------------
# ACTION EXECUTION
# -----------------------------

def execute_action(state, db, action):
    tool = action.get("tool", "")
    reason = action.get("reason", "")
    subqueries = action.get("subqueries", [])

    state["action_history"].append({
        "tool": tool,
        "reason": reason,
        "subqueries": subqueries
    })

    result = None

    if tool == "search_memory":
        result = tool_search_memory(state)

    elif tool == "search_transcript":
        result = tool_search_transcript(state, db, subqueries)

    elif tool == "search_web":
        result = tool_search_web(state, subqueries)

    elif tool == "draft_answer":
        result = action_draft(state)

    elif tool == "finalize":
        result = finalize(state)

    else:
        result = log_observation(
            state,
            "unknown_action",
            f"Skipped unknown tool: {tool}"
        )

    if result is None:
        raise RuntimeError(f"Tool '{tool}' returned None")

    return result


# -----------------------------
# RUN AGENT
# -----------------------------

def run_agent(db, query, chat_history=None):
    state = initialize_state(query)
    state["chat_history"] = chat_history or []

    state = action_plan(state)
    if state is None:
        raise RuntimeError("action_plan returned None")

    actions = state.get("action_plan", [])

    if not actions:
        return finalize(state)

    for action in actions:
        if state is None:
            raise RuntimeError(f"State became None before action: {action}")

        tool = action.get("tool", "")
        state["current_step"] += 1

        if tool in {"search_transcript", "search_web", "search_memory", "draft_answer"}:
            new_state = execute_action(state, db, action)

            if new_state is None:
                raise RuntimeError(f"execute_action returned None for tool='{tool}' action={action}")

            state = new_state

        elif tool == "finalize":
            new_state = finalize(state)

            if new_state is None:
                raise RuntimeError("finalize returned None")

            return new_state

    final_state = finalize(state)

    if final_state is None:
        raise RuntimeError("finalize returned None at end of run_agent")

    return final_state

# import json
# import os
# import re
# from dotenv import load_dotenv

# from langchain_community.document_loaders import YoutubeLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_core.prompts import PromptTemplate
# from langchain_groq import ChatGroq
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS

# load_dotenv(".env")

# embeddings = HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
# )

# llm = ChatGroq(
#     model="llama-3.1-8b-instant",
#     temperature=0
# )

# MEMORY_FILE = "memory_store.json"


# # -----------------------------
# # MEMORY UTILITIES
# # -----------------------------

# def load_memory():
#     if not os.path.exists(MEMORY_FILE):
#         return []

#     try:
#         with open(MEMORY_FILE, "r", encoding="utf-8") as f:
#             return json.load(f)
#     except Exception:
#         return []


# def save_memory(memory):
#     with open(MEMORY_FILE, "w", encoding="utf-8") as f:
#         json.dump(memory, f, indent=2, ensure_ascii=False)


# def search_memory(query):
#     memory = load_memory()

#     if not memory:
#         return []

#     texts = []
#     valid_memory = []

#     for m in memory:
#         topic = str(m.get("topic", ""))
#         facts = m.get("facts", [])
#         if not isinstance(facts, list):
#             facts = []

#         text = topic + " " + " ".join(str(x) for x in facts)
#         if text.strip():
#             texts.append(text)
#             valid_memory.append(m)

#     if not texts:
#         return []

#     try:
#         vector = FAISS.from_texts(texts, embeddings)
#         docs = vector.similarity_search(query, k=min(3, len(texts)))
#     except Exception:
#         return []

#     results = []

#     for d in docs:
#         try:
#             idx = texts.index(d.page_content)
#             results.append(valid_memory[idx])
#         except ValueError:
#             continue

#     return results


# def store_memory(answer):
#     prompt = PromptTemplate(
#         input_variables=["answer"],
#         template="""
# Extract reusable knowledge from this answer.

# Answer:
# {answer}

# Return JSON:

# {{
#  "topic":"...",
#  "facts":["fact","fact"],
#  "importance":0.0
# }}

# Rules:
# - facts should be short reusable knowledge points.
# - importance should be between 0.0 and 1.0.
# - Do not include filler text.
# """
#     )

#     chain = prompt | llm

#     try:
#         raw = chain.invoke({"answer": answer}).content
#         data = extract_json(raw)

#         if not data:
#             return

#         if data.get("importance", 0) < 0.6:
#             return

#         memory = load_memory()
#         memory.append(data)
#         save_memory(memory)

#     except Exception:
#         return


# # -----------------------------
# # VECTOR DB
# # -----------------------------

# def create_vector_db_from_youtube_url(video_url):
#     loader = YoutubeLoader.from_youtube_url(
#         video_url,
#         add_video_info=False,
#         language=["en-US", "en", "id"]
#     )

#     transcript = loader.load()

#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=1000,
#         chunk_overlap=100
#     )

#     docs = splitter.split_documents(transcript)
#     db = FAISS.from_documents(docs, embeddings)

#     return db


# # -----------------------------
# # UTILITIES
# # -----------------------------

# def extract_json(text):
#     text = text.strip()

#     # Strip markdown fences
#     if text.startswith("```json"):
#         text = text[7:].strip()
#     elif text.startswith("```"):
#         text = text[3:].strip()

#     if text.endswith("```"):
#         text = text[:-3].strip()

#     # Try direct parse first
#     try:
#         return json.loads(text)
#     except Exception:
#         pass

#     # Try from first opening brace to last closing brace
#     start = text.find("{")
#     end = text.rfind("}")

#     if start != -1 and end != -1 and end > start:
#         candidate = text[start:end + 1].strip()
#         try:
#             return json.loads(candidate)
#         except Exception:
#             pass

#     # Regex fallback
#     match = re.search(r"\{.*\}", text, re.DOTALL)
#     if match:
#         candidate = match.group(0).strip()
#         try:
#             return json.loads(candidate)
#         except Exception:
#             pass

#     return None

# def repair_json_with_llm(raw_text):
#     prompt = PromptTemplate(
#         input_variables=["raw_text"],
#         template="""
# The following text was intended to be JSON but may be malformed.

# Fix it and return ONLY valid JSON.

# Expected schema:

# {{
#  "blocks":[
#   {{
#    "type":"paragraph|bullets|quote",
#    "heading":"",
#    "content":"",
#    "items":[]
#   }}
#  ],
#  "follow_up":[
#   {{"question":"","why":""}}
#  ]
# }}

# Text to repair:
# {raw_text}
# """
#     )

#     chain = prompt | llm

#     try:
#         repaired_raw = chain.invoke({"raw_text": raw_text}).content
#         return extract_json(repaired_raw)
#     except Exception:
#         return None

# def dedupe_passages(passages):
#     seen = set()
#     unique = []

#     for p in passages:
#         content = p["content"].strip()
#         if content not in seen:
#             seen.add(content)
#             unique.append(p)

#     return unique


# def rank_passages(passages, query):
#     keywords = query.lower().split()
#     scored = []

#     for p in passages:
#         text = p["content"].lower()
#         score = sum(1 for k in keywords if k in text)
#         scored.append((score, p))

#     scored.sort(key=lambda x: x[0], reverse=True)
#     return [p for _, p in scored]


# def is_resource_request(query: str) -> bool:
#     q = query.lower()

#     signals = [
#         "resource", "resources", "learn more", "read more", "references",
#         "recommendations", "recommend", "where can i learn", "further reading",
#         "more topics", "more about that", "sources", "docs", "documentation",
#         "articles", "papers", "books", "videos", "lectures", "materials",
#         "referensi", "sumber", "bacaan", "materi", "belajar lebih lanjut",
#         "rekomendasi", "resource for more"
#     ]

#     return any(s in q for s in signals)


# def clean_follow_up_items(follow_up):
#     if not isinstance(follow_up, list):
#         return []

#     cleaned = []

#     for item in follow_up:
#         if not isinstance(item, dict):
#             continue

#         question = str(item.get("question", "")).strip()
#         why = str(item.get("why", "")).strip()

#         bad_question = question.lower() in {
#             "question", "example", "placeholder", "suggestion", "optional"
#         }
#         bad_why = why.lower() in {
#             "why", "reason", "example", "placeholder", "optional"
#         }

#         if bad_question or not question:
#             continue

#         if bad_why:
#             why = ""

#         cleaned.append({
#             "question": question,
#             "why": why
#         })

#     return cleaned


# def clean_blocks(blocks):
#     if not isinstance(blocks, list):
#         return []

#     cleaned_blocks = []

#     banned_headings = {
#         "optional", "heading", "title", "blocks", "follow-up",
#         "follow up", "paragraph", "bullets", "quote"
#     }

#     banned_prefixes = (
#         "paragraph:",
#         "bullets:",
#         "quote:",
#         "blocks:",
#         "follow-up:",
#         "follow up:"
#     )

#     for block in blocks:
#         if not isinstance(block, dict):
#             continue

#         block_type = str(block.get("type", "paragraph")).strip().lower()
#         if block_type not in {"paragraph", "bullets", "quote"}:
#             block_type = "paragraph"

#         heading = str(block.get("heading", "")).strip()
#         content = str(block.get("content", "")).strip()
#         items = block.get("items", [])

#         if not isinstance(items, list):
#             items = []

#         if heading.lower() in banned_headings:
#             heading = ""

#         if content.lower() in {"text", "content", "example", "placeholder"}:
#             content = ""

#         # kill meta/schema-style content
#         lowered_content = content.lower()
#         if any(lowered_content.startswith(prefix) for prefix in banned_prefixes):
#             content = ""

#         cleaned_items = []
#         for item in items:
#             item = str(item).strip()
#             lowered_item = item.lower()

#             if not item:
#                 continue
#             if lowered_item in {"bullet", "item", "example", "placeholder"}:
#                 continue
#             if any(lowered_item.startswith(prefix) for prefix in banned_prefixes):
#                 continue

#             cleaned_items.append(item)

#         # special case: if paragraph content is empty but looks like a quoted schema label, drop it
#         if not content and not cleaned_items:
#             continue

#         cleaned_blocks.append({
#             "type": block_type,
#             "heading": heading,
#             "content": content,
#             "items": cleaned_items
#         })

#     return cleaned_blocks


# # -----------------------------
# # AGENT STATE
# # -----------------------------

# def initialize_state(query):
#     return {
#         "query": query,
#         "plan": None,
#         "subqueries": [],
#         "pending_subqueries": [],
#         "used_subqueries": [],
#         "retrieved_passages": [],
#         "memory_hits": [],
#         "draft": None,
#         "final": None
#     }


# # -----------------------------
# # PLAN
# # -----------------------------

# def action_plan(state):
#     prompt = PromptTemplate(
#         input_variables=["query"],
#         template="""
# User question:
# {query}

# Return JSON:

# {{
#  "goal":"...",
#  "task_type":"explanation|summary|comparison|general|resource_request",
#  "subqueries":["query","query"],
#  "exploration_angles":["idea","idea"]
# }}

# Rules:
# - task_type should reflect the main intent.
# - If the user is asking for recommendations, references, resources, reading, or what to explore next, use "resource_request".
# - subqueries should help answer the question.
# - exploration_angles should suggest deeper directions related to the actual topic.
# - Avoid generic unrelated angles.
# """
#     )

#     chain = prompt | llm
#     raw = chain.invoke({"query": state["query"]}).content
#     plan = extract_json(raw)

#     if not plan:
#         plan = {
#             "goal": state["query"],
#             "task_type": "resource_request" if is_resource_request(state["query"]) else "general",
#             "subqueries": [state["query"]],
#             "exploration_angles": []
#         }

#     if is_resource_request(state["query"]):
#         plan["task_type"] = "resource_request"

#     if not isinstance(plan.get("subqueries"), list) or not plan.get("subqueries"):
#         plan["subqueries"] = [state["query"]]

#     if not isinstance(plan.get("exploration_angles"), list):
#         plan["exploration_angles"] = []

#     state["plan"] = plan
#     state["subqueries"] = plan["subqueries"]
#     state["pending_subqueries"] = plan["subqueries"].copy()

#     return state


# # -----------------------------
# # RETRIEVE
# # -----------------------------

# def action_retrieve(state, db):
#     if not state["pending_subqueries"]:
#         return state

#     query = state["pending_subqueries"].pop(0)

#     search_query = f"""
# User question:
# {state["query"]}

# Search focus:
# {query}
# """

#     docs = db.similarity_search(search_query, k=3)

#     passages = []

#     for doc in docs:
#         passages.append({
#             "query": query,
#             "content": doc.page_content
#         })

#     state["used_subqueries"].append(query)
#     state["retrieved_passages"].extend(passages)

#     state["retrieved_passages"] = dedupe_passages(state["retrieved_passages"])
#     state["retrieved_passages"] = rank_passages(
#         state["retrieved_passages"],
#         state["query"]
#     )

#     return state


# def should_keep_follow_up(query: str, task_type: str, follow_up: list) -> bool:
#     if not follow_up:
#         return False

#     q = query.lower()

#     trigger_terms = [
#         "more", "next", "resource", "resources", "recommend", "explore",
#         "learn", "further", "reading", "topics", "what else",
#         "referensi", "sumber", "bacaan", "materi", "lanjutan", "rekomendasi"
#     ]

#     if task_type == "resource_request":
#         return True

#     if any(term in q for term in trigger_terms):
#         return True

#     return False

# # -----------------------------
# # DRAFT ANSWER
# # -----------------------------

# def action_draft(state):

#     passages = "\n\n".join(
#         [p["content"] for p in state["retrieved_passages"][:8]]
#     )

#     memory = "\n".join(
#         ["• " + str(m.get("topic", "")) + ": " + ", ".join(str(x) for x in m.get("facts", []))
#          for m in state["memory_hits"]]
#     )

#     exploration_angles = state.get("plan", {}).get("exploration_angles", [])
#     exploration_text = "\n".join([f"- {a}" for a in exploration_angles])

#     task_type = state.get("plan", {}).get("task_type", "general")

#     query_lower = state["query"].lower()

#     paragraph_signals = [
#         "paragraph", "paragraf", "dalam paragraf", "jelaskan",
#         "explain", "uraikan", "detailed", "detail", "elaborate",
#         "bukan poin", "jangan poin", "tanpa poin",
#         "bukan bullet", "jangan bullet", "tanpa bullet",
#         "jangan list", "tanpa list",
#         "yang anda berikan adalah poin", "yang kamu berikan adalah poin",
#         "saya mau paragraf", "saya ingin paragraf", "buat paragraf",
#         "jangan berupa poin", "jangan dalam bentuk poin",
#         "ubah ke paragraf", "tolong paragraf"
#     ]

#     bullet_signals = [
#         "points", "point", "bullet", "bullets", "list", "daftar", "poin"
#     ]

#     negative_bullet_patterns = [
#         "bukan poin", "jangan poin", "tanpa poin",
#         "bukan bullet", "jangan bullet", "tanpa bullet",
#         "jangan list", "tanpa list",
#         "yang anda berikan adalah poin", "yang kamu berikan adalah poin",
#         "jangan berupa poin", "jangan dalam bentuk poin"
#     ]

#     if any(signal in query_lower for signal in paragraph_signals):
#         response_style = "paragraph_preferred"
#     elif any(signal in query_lower for signal in negative_bullet_patterns):
#         response_style = "paragraph_preferred"
#     elif any(signal in query_lower for signal in bullet_signals):
#         response_style = "bullets_allowed"
#     else:
#         response_style = "natural"

#     prompt = PromptTemplate(
#         input_variables=[
#             "query",
#             "passages",
#             "memory",
#             "exploration_text",
#             "task_type",
#             "response_style"
#         ],
#         template="""
# Question:
# {query}

# Task type:
# {task_type}

# Requested response style:
# {response_style}

# Relevant memory:
# {memory}

# Transcript passages:
# {passages}

# Possible exploration directions:
# {exploration_text}

# Return JSON only:

# {{
#  "blocks":[
#   {{
#    "type":"paragraph|bullets|quote",
#    "heading":"natural heading or empty string",
#    "content":"meaningful explanation text",
#    "items":["bullet point"]
#   }}
#  ],
#  "follow_up":[
#   {{"question":"specific next question","why":"why this helps"}}
#  ]
# }}

# Rules:
# - The blocks must contain the actual answer, not explanations of the schema.
# - Do NOT create headings like "Blocks", "Follow-up", "Paragraph", "Bullets", or "Quote".
# - Do NOT output text like "Paragraph:" or "Bullets:".
# - Do NOT use placeholder words like "optional", "text", "bullet", or "example".
# - Do not write any introductory text before the JSON.
# - Do not write any explanatory sentence like "Berikut adalah jawaban..." before the JSON.
# - Return JSON only.
# - Keep the answer grounded in the transcript and relevant memory.

# Style rules:
# - If response_style is "paragraph_preferred", answer mainly in paragraph blocks and avoid bullet blocks unless absolutely necessary.
# - If response_style is "paragraph_preferred", prefer 1–3 substantial paragraph blocks.
# - If response_style is "bullets_allowed", bullet blocks are acceptable when useful.
# - If response_style is "natural", choose the structure that fits best.

# Follow-up rules:
# - Follow_up suggestions are OPTIONAL.
# - Only include follow_up if it genuinely helps the user explore the topic further.
# - If the question is narrow or factual, return an empty follow_up list.
# - Avoid repeating recommendation patterns across answers.

# Additional rules for task_type = resource_request:
# - The user is asking for resources or learning directions.
# - Since this system has no web search tool yet, do NOT fabricate links.
# - Instead suggest useful topics, directions, or types of resources someone should look for.
# """
#     )

#     chain = prompt | llm

#     raw = chain.invoke({
#         "query": state["query"],
#         "passages": passages,
#         "memory": memory,
#         "exploration_text": exploration_text,
#         "task_type": task_type,
#         "response_style": response_style
#     }).content

#     parsed = extract_json(raw)

#     if parsed is None:
#         parsed = repair_json_with_llm(raw)

#     if parsed is None:
#         parsed = {
#             "blocks": [
#                 {
#                     "type": "paragraph",
#                     "heading": "",
#                     "content": "I couldn't turn that response into clean structured output.",
#                     "items": []
#                 }
#             ],
#             "follow_up": []
#         }

#     parsed["blocks"] = clean_blocks(parsed.get("blocks", []))
#     parsed["follow_up"] = clean_follow_up_items(parsed.get("follow_up", []))

#     # If paragraph mode is requested, strongly suppress bullet blocks
#     if response_style == "paragraph_preferred":
#         paragraph_blocks = [
#             b for b in parsed["blocks"]
#             if b.get("type") == "paragraph" and str(b.get("content", "")).strip()
#         ]

#         quote_blocks = [
#             b for b in parsed["blocks"]
#             if b.get("type") == "quote" and str(b.get("content", "")).strip()
#         ]

#         if paragraph_blocks:
#             parsed["blocks"] = paragraph_blocks + quote_blocks
#         else:
#             bullet_items = []
#             for b in parsed["blocks"]:
#                 if b.get("type") == "bullets":
#                     bullet_items.extend(
#                         [str(item).strip() for item in b.get("items", []) if str(item).strip()]
#                     )

#             if bullet_items:
#                 merged_text = " ".join(bullet_items)
#                 parsed["blocks"] = [
#                     {
#                         "type": "paragraph",
#                         "heading": "",
#                         "content": merged_text,
#                         "items": []
#                     }
#                 ]

#     followup_triggers = [
#         "more", "next", "resource", "resources",
#         "recommend", "explore", "learn",
#         "further", "reading", "topics",
#         "referensi", "sumber", "bacaan",
#         "materi", "lanjutan", "rekomendasi"
#     ]

#     allow_followups = False

#     if task_type == "resource_request":
#         allow_followups = True

#     if any(term in query_lower for term in followup_triggers):
#         allow_followups = True

#     if not allow_followups:
#         parsed["follow_up"] = []

#     if not parsed["blocks"]:
#         parsed["blocks"] = [
#             {
#                 "type": "paragraph",
#                 "heading": "",
#                 "content": "I couldn't structure that response cleanly, but I can help clarify the topic if you ask more specifically.",
#                 "items": []
#             }
#         ]

#     state["draft"] = parsed
#     return state


# # -----------------------------
# # FINALIZE
# # -----------------------------

# def finalize(state):
#     if state["draft"]:
#         state["final"] = state["draft"]

#     if state["final"] is None:
#         state["final"] = {
#             "blocks": [
#                 {
#                     "type": "paragraph",
#                     "heading": "Response",
#                     "content": "The agent could not produce structured output.",
#                     "items": []
#                 }
#             ],
#             "follow_up": []
#         }

#     try:
#         store_memory(json.dumps(state["final"], ensure_ascii=False))
#     except Exception:
#         pass

#     return state


# # -----------------------------
# # RUN AGENT
# # -----------------------------

# def run_agent(db, query):
#     state = initialize_state(query)

#     state["memory_hits"] = search_memory(query)
#     state = action_plan(state)

#     while state["pending_subqueries"]:
#         state = action_retrieve(state, db)

#     state = action_draft(state)
#     state = finalize(state)

#     return state




# import json
# import os
# import re
# from dotenv import load_dotenv

# from langchain_community.document_loaders import YoutubeLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_core.prompts import PromptTemplate
# from langchain_groq import ChatGroq
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS

# load_dotenv(".env")

# embeddings = HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
# )

# llm = ChatGroq(
#     model="llama-3.1-8b-instant",
#     temperature=0
# )

# MEMORY_FILE = "memory_store.json"


# # -----------------------------
# # MEMORY UTILITIES
# # -----------------------------

# def load_memory():

#     if not os.path.exists(MEMORY_FILE):
#         return []

#     with open(MEMORY_FILE, "r") as f:
#         return json.load(f)


# def save_memory(memory):

#     with open(MEMORY_FILE, "w") as f:
#         json.dump(memory, f, indent=2)


# def search_memory(query):

#     memory = load_memory()

#     if not memory:
#         return []

#     texts = [
#         m["topic"] + " " + " ".join(m["facts"])
#         for m in memory
#     ]

#     vector = FAISS.from_texts(texts, embeddings)

#     docs = vector.similarity_search(query, k=3)

#     results = []

#     for d in docs:
#         idx = texts.index(d.page_content)
#         results.append(memory[idx])

#     return results


# def store_memory(answer):

#     prompt = PromptTemplate(
#     input_variables=["answer"],
#     template="""
# Extract reusable knowledge.

# Answer:
# {answer}

# Return JSON:

# {{
#  "topic":"...",
#  "facts":["fact","fact"],
#  "importance":0.0
# }}
# """
# )

#     chain = prompt | llm

#     raw = chain.invoke({"answer": answer}).content

#     data = extract_json(raw)

#     if not data:
#         return

#     if data.get("importance",0) < 0.6:
#         return

#     memory = load_memory()

#     memory.append(data)

#     save_memory(memory)


# # -----------------------------
# # VECTOR DB
# # -----------------------------

# def create_vector_db_from_youtube_url(video_url):

#     loader = YoutubeLoader.from_youtube_url(
#         video_url,
#         add_video_info=False,
#         language=["en-US","en","id"]
#     )

#     transcript = loader.load()

#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=1000,
#         chunk_overlap=100
#     )

#     docs = splitter.split_documents(transcript)

#     db = FAISS.from_documents(docs, embeddings)

#     return db


# # -----------------------------
# # UTILITIES
# # -----------------------------

# def extract_json(text):

#     text = text.strip()

#     if text.startswith("```json"):
#         text = text[7:]

#     if text.endswith("```"):
#         text = text[:-3]

#     try:
#         return json.loads(text)
#     except:
#         pass

#     match = re.search(r"\{.*\}", text, re.DOTALL)

#     if match:
#         try:
#             return json.loads(match.group(0))
#         except:
#             return None

#     return None


# def dedupe_passages(passages):

#     seen=set()
#     unique=[]

#     for p in passages:

#         c=p["content"].strip()

#         if c not in seen:
#             seen.add(c)
#             unique.append(p)

#     return unique


# def rank_passages(passages, query):

#     keywords=query.lower().split()

#     scored=[]

#     for p in passages:

#         text=p["content"].lower()

#         score=sum(1 for k in keywords if k in text)

#         scored.append((score,p))

#     scored.sort(key=lambda x:x[0], reverse=True)

#     return [p for _,p in scored]


# # -----------------------------
# # AGENT STATE
# # -----------------------------

# def initialize_state(query):

#     return{
#         "query":query,
#         "plan":None,
#         "subqueries":[],
#         "pending_subqueries":[],
#         "used_subqueries":[],
#         "retrieved_passages":[],
#         "memory_hits":[],
#         "draft":None,
#         "refined":None,
#         "final":None
#     }


# # -----------------------------
# # PLAN
# # -----------------------------

# def action_plan(state):

#     prompt=PromptTemplate(
#     input_variables=["query"],
#     template="""
# User question:
# {query}

# Return JSON:

# {{
#  "goal":"...",
#  "task_type":"explanation|summary|comparison|general",
#  "subqueries":["query","query"],
#  "exploration_angles":["idea","idea"]
# }}
# """
# )

#     chain=prompt|llm

#     raw=chain.invoke({"query":state["query"]}).content

#     plan=extract_json(raw)

#     if not plan:
#         plan={
#             "goal":state["query"],
#             "task_type":"general",
#             "subqueries":[state["query"]],
#             "exploration_angles":[]
#         }

#     state["plan"]=plan
#     state["subqueries"]=plan["subqueries"]
#     state["pending_subqueries"]=plan["subqueries"].copy()

#     return state


# # -----------------------------
# # RETRIEVE
# # -----------------------------

# def action_retrieve(state, db):

#     if not state["pending_subqueries"]:
#         return state

#     query=state["pending_subqueries"].pop(0)

#     search_query=f"""
# User question:
# {state["query"]}

# Search focus:
# {query}
# """

#     docs=db.similarity_search(search_query,k=3)

#     passages=[]

#     for doc in docs:

#         passages.append({
#             "query":query,
#             "content":doc.page_content
#         })

#     state["used_subqueries"].append(query)

#     state["retrieved_passages"].extend(passages)

#     state["retrieved_passages"]=dedupe_passages(state["retrieved_passages"])

#     state["retrieved_passages"]=rank_passages(
#         state["retrieved_passages"],
#         state["query"]
#     )

#     return state


# # -----------------------------
# # DRAFT ANSWER
# # -----------------------------

# def action_draft(state):

#     passages="\n\n".join(
#         [p["content"] for p in state["retrieved_passages"][:8]]
#     )

#     memory="\n".join(
#         ["• "+m["topic"]+": "+", ".join(m["facts"]) for m in state["memory_hits"]]
#     )

#     prompt = PromptTemplate(
#     input_variables=["query", "passages", "memory"],
#     template="""
# Question:
# {query}

# Relevant memory:
# {memory}

# Transcript passages:
# {passages}

# Return JSON:

# {{
#  "blocks":[
#   {{
#    "type":"paragraph|bullets|quote",
#    "heading":"optional",
#    "content":"text",
#    "items":["bullet"]
#   }}
#  ],
#  "follow_up":[
#   {{"question":"...","why":"..."}}
#  ]
# }}
# """
# )

#     chain=prompt|llm

#     raw=chain.invoke({
#         "query":state["query"],
#         "passages":passages,
#         "memory":memory
#     }).content

#     parsed = extract_json(raw)

#     if parsed is None:
#         parsed = {
#             "blocks":[
#                 {
#                     "type":"paragraph",
#                     "heading":"Response",
#                     "content":raw,
#                     "items":[]
#                 }
#             ],
#             "follow_up":[]
#         }

#     state["draft"] = parsed

#     return state


# # -----------------------------
# # FINALIZE
# # -----------------------------

# def finalize(state):

#     if state["draft"]:
#         state["final"]=state["draft"]

#     if state["final"]:
#         store_memory(json.dumps(state["final"]))

#     return state


# # -----------------------------
# # RUN AGENT
# # -----------------------------

# def run_agent(db, query):

#     state=initialize_state(query)

#     state["memory_hits"]=search_memory(query)

#     state=action_plan(state)

#     while state["pending_subqueries"]:

#         state=action_retrieve(state, db)

#     state=action_draft(state)

#     state=finalize(state)

#     return state


# import json
# import re

# from dotenv import load_dotenv
# from langchain_community.document_loaders import YoutubeLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_core.prompts import PromptTemplate
# from langchain_groq import ChatGroq
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS

# load_dotenv(dotenv_path=".env")

# embeddings = HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
# )


# def create_vector_db_from_youtube_url(video_url: str) -> FAISS:
#     loader = YoutubeLoader.from_youtube_url(
#         video_url,
#         add_video_info=False,
#         language=["en-US", "en", "id"]
#     )
#     transcript = loader.load()

#     text_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=1000,
#         chunk_overlap=100
#     )

#     docs = text_splitter.split_documents(transcript)
#     db = FAISS.from_documents(docs, embeddings)
#     return db


# def extract_json_object(raw_response: str) -> str | None:
#     """
#     Recover a JSON object even if the model adds extra text or code fences.
#     """
#     raw_response = raw_response.strip()

#     if raw_response.startswith("```json"):
#         raw_response = raw_response[len("```json"):].strip()
#     elif raw_response.startswith("```"):
#         raw_response = raw_response[len("```"):].strip()

#     if raw_response.endswith("```"):
#         raw_response = raw_response[:-3].strip()

#     # Try parsing the whole response first
#     try:
#         json.loads(raw_response)
#         return raw_response
#     except Exception:
#         pass

#     # Fallback: extract the first JSON object found
#     match = re.search(r"\{.*\}", raw_response, re.DOTALL)
#     if match:
#         candidate = match.group(0)
#         try:
#             json.loads(candidate)
#             return candidate
#         except Exception:
#             return None

#     return None


# def normalize_block(block: dict) -> dict:
#     block_type = block.get("type", "paragraph")

#     normalized = {
#         "type": block_type,
#         "heading": block.get("heading", ""),
#         "content": block.get("content", ""),
#         "items": block.get("items", [])
#     }

#     if not isinstance(normalized["items"], list):
#         normalized["items"] = []

#     return normalized


# def normalize_response(parsed: dict) -> dict:
#     blocks = parsed.get("blocks", [])

#     if not isinstance(blocks, list):
#         blocks = []

#     normalized_blocks = [
#         normalize_block(block)
#         for block in blocks
#         if isinstance(block, dict)
#     ]

#     return {
#         "blocks": normalized_blocks
#     }


# def get_response_from_query(db, query, k=6):
#     docs = db.similarity_search(query, k=k)

#     docs_page_content = "\n\n".join(
#         [f"[Passage {i+1}]\n{d.page_content}" for i, d in enumerate(docs)]
#     )

#     llm = ChatGroq(
#         model="llama-3.1-8b-instant",
#         temperature=0
#     )

#     prompt = PromptTemplate(
#         input_variables=["question", "docs"],
#         template="""
# You are a helpful assistant answering questions about a YouTube transcript.

# Question:
# {question}

# Transcript passages:
# {docs}

# Return ONLY one valid JSON object.

# Use this schema:

# {{
#   "blocks": [
#     {{
#       "type": "paragraph" | "bullets" | "quote",
#       "heading": "optional heading",
#       "content": "text content for paragraph or quote blocks",
#       "items": ["bullet 1", "bullet 2"]
#     }}
#   ]
# }}

# Rules:
# - Choose the response structure dynamically based on the user's question.
# - Different questions should be allowed to produce different headings, different numbers of blocks, and different layouts.
# - Do NOT force the same headings every time.
# - Do NOT default to generic headings like "Answer", "Key Points", "Evidence", or "Summary" unless they genuinely fit the specific question.
# - Use only transcript-supported facts.
# - Do not invent facts.
# - If something is unclear or unsupported, mention that naturally inside an appropriate block.
# - If useful, include supporting transcript-based material as one or more quote or bullet blocks.
# - Use only the number of blocks needed, but do not be too brief.
# - For simple factual questions, a shorter response is fine.
# - For explanation, comparison, analysis, "jelaskan", "explain", "why", or "how" questions, give a noticeably more developed answer with deeper explanation and stronger synthesis across the transcript.
# - Do not just list points. Explain what they mean and how they relate.
# - Prefer at least 2-4 substantial blocks when the question asks for explanation or elaboration.
# - Paragraph blocks should usually contain 3-6 sentences when the user is asking for explanation.
# - For "paragraph" blocks, fill "content".
# - For "bullets" blocks, fill "items".
# - For "quote" blocks, fill "content".
# - Keep the output readable, natural, and shaped around the user's prompt.
# - Do not include markdown fences.
# - Do not write any text before or after the JSON object.
# """
#     )

#     chain = prompt | llm
#     raw_response = chain.invoke({
#         "question": query,
#         "docs": docs_page_content
#     }).content

#     extracted = extract_json_object(raw_response)

#     if extracted:
#         try:
#             parsed = json.loads(extracted)
#             return normalize_response(parsed), docs
#         except Exception:
#             pass

#     fallback = {
#         "blocks": [
#             {
#                 "type": "paragraph",
#                 "heading": "Response",
#                 "content": raw_response,
#                 "items": []
#             }
#         ]
#     }

#     return fallback, docs

# import json

# from dotenv import load_dotenv
# from langchain_community.document_loaders import YoutubeLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_core.prompts import PromptTemplate
# from langchain_groq import ChatGroq
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS

# load_dotenv(dotenv_path=".env")

# embeddings = HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
# )


# def create_vector_db_from_youtube_url(video_url: str) -> FAISS:
#     loader = YoutubeLoader.from_youtube_url(
#         video_url,
#         add_video_info=False,
#         language=["en-US", "en", "id"]
#     )
#     transcript = loader.load()

#     text_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=1000,
#         chunk_overlap=100
#     )

#     docs = text_splitter.split_documents(transcript)
#     db = FAISS.from_documents(docs, embeddings)

#     return db


# def clean_json_response(raw_response: str) -> str:
#     raw_response = raw_response.strip()

#     if raw_response.startswith("```json"):
#         raw_response = raw_response.removeprefix("```json").strip()
#     elif raw_response.startswith("```"):
#         raw_response = raw_response.removeprefix("```").strip()

#     if raw_response.endswith("```"):
#         raw_response = raw_response.removesuffix("```").strip()

#     return raw_response


# def get_response_from_query(db, query, k=4):
#     docs = db.similarity_search(query, k=k)

#     docs_page_content = "\n\n".join(
#         [f"[Chunk {i+1}]\n{d.page_content}" for i, d in enumerate(docs)]
#     )

#     llm = ChatGroq(
#         model="llama-3.1-8b-instant",
#         temperature=0
#     )

#     prompt = PromptTemplate(
#         input_variables=["question", "docs"],
#         template="""
# You are a helpful assistant answering questions about a YouTube transcript.

# Question:
# {question}

# Transcript:
# {docs}

# Return ONLY valid JSON in this exact schema:

# {{
#   "direct_answer": "short answer here",
#   "key_points": ["point 1", "point 2", "point 3"],
#   "evidence": ["evidence 1", "evidence 2"],
#   "uncertainty": "what is missing or unclear"
# }}

# Rules:
# - Use only transcript-supported facts.
# - Do not invent facts.
# - If unsure, say so in the uncertainty field.
# - Do not include markdown fences.
# - Always return all four keys, even if some fields are brief.
# """
#     )

#     chain = prompt | llm
#     raw_response = chain.invoke({
#         "question": query,
#         "docs": docs_page_content
#     }).content

#     cleaned_response = clean_json_response(raw_response)

#     try:
#         parsed = json.loads(cleaned_response)

#         parsed = {
#             "direct_answer": parsed.get("direct_answer", ""),
#             "key_points": parsed.get("key_points", []),
#             "evidence": parsed.get("evidence", []),
#             "uncertainty": parsed.get("uncertainty", "")
#         }

#     except Exception:
#         parsed = {
#             "direct_answer": raw_response,
#             "key_points": [],
#             "evidence": [],
#             "uncertainty": "Could not parse structured output."
#         }

#     return parsed, docs




# from dotenv import load_dotenv
# from langchain_community.document_loaders import YoutubeLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_core.prompts import PromptTemplate
# from langchain_classic.chains import LLMChain

# from langchain_groq import ChatGroq
# from langchain_community.embeddings import HuggingFaceEmbeddings

# from langchain_community.vectorstores import FAISS


# # from langchain_classic.chains.retrieval_qa.base import RetrievalQA

# load_dotenv(dotenv_path=".env")


# embeddings = HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
# )

# def create_vector_db_from_youtube_url(video_url: str) -> FAISS:
#     loader = YoutubeLoader.from_youtube_url(video_url, add_video_info=False,
#     language=["en-US", "en", "id"])
#     transcript = loader.load()

#     text_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=1000, 
#         chunk_overlap=100)
    
#     docs = text_splitter.split_documents(transcript)

#     db = FAISS.from_documents(docs, embeddings)

#     return db
    
# prompt = PromptTemplate(
#     input_variables=["question", "docs"],
#     template="""
# You are a helpful assistant answering questions about a YouTube transcript.

# Question:
# {question}

# Transcript:
# {docs}

# Return ONLY valid JSON in this schema:

# {{
#   "direct_answer": "short answer here",
#   "key_points": ["point 1", "point 2", "point 3"],
#   "evidence": ["evidence 1", "evidence 2"],
#   "uncertainty": "what is missing or unclear"
# }}

# Rules:
# - Use only transcript-supported facts.
# - If unsure, say so in the uncertainty field.
# - Do not include markdown fences.
# """
# )    

# import json

# def get_response_from_query(db, query, k=4):
#     docs = db.similarity_search(query, k=k)
#     docs_page_content = "\n\n".join(
#         [f"[Chunk {i+1}]\n{d.page_content}" for i, d in enumerate(docs)]
#     )

#     llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)

#     prompt = PromptTemplate(
#         input_variables=["question", "docs"],
#         template="""
# You are a helpful assistant answering questions about a YouTube transcript.

# Question:
# {question}

# Transcript:
# {docs}

# Return ONLY valid JSON in this schema:

# {{
#   "direct_answer": "short answer here",
#   "key_points": ["point 1", "point 2", "point 3"],
#   "evidence": ["evidence 1", "evidence 2"],
#   "uncertainty": "what is missing or unclear"
# }}
# """
#     )

#     chain = prompt | llm
#     raw_response = chain.invoke({
#         "question": query,
#         "docs": docs_page_content
#     }).content

#     try:
#         parsed = json.loads(raw_response)
#     except Exception:
#         parsed = {
#             "direct_answer": raw_response,
#             "key_points": [],
#             "evidence": [],
#             "uncertainty": "Could not parse structured output."
#         }

#     return parsed, docs

# def get_response_from_query(db, query, k=4):

#     docs = db.similarity_search(query, k=k)
#     docs_page_content = " ".join([d.page_content for d in docs])

#     llm = ChatGroq(
#     model="llama-3.1-8b-instant",
#     temperature=0
#     )

#     prompt = PromptTemplate(
#         input_variables=["question", "docs"],
#         template="""
#         You are a helpful assistant that that can answer questions about youtube videos 
#         based on the video's transcript.
        
#         Answer the following question: {question}
#         By searching the following video transcript: {docs}
        
#         Only use the factual information from the transcript to answer the question.
        
#         If you feel like you don't have enough information to answer the question, say "I don't know".
        
#         Your answers should be verbose and detailed.
#         """,
#     )

#     chain = LLMChain(llm=llm, prompt=prompt)

#     response = chain.run(question=query, docs=docs_page_content)
#     response = response.replace("\n", "")
#     return response, docs