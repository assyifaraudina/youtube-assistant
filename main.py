import streamlit as st
import langchain_helper as lch

st.set_page_config(page_title="YouTube Research Agent")
st.title("YouTube Research Agent")


# -----------------------------
# SESSION STATE
# -----------------------------

def ensure_session_state():
    defaults = {
        "db": None,
        "yt_url": "",
        "loaded_video_url": "",
        "chat_histories": {},
        "show_debug": False,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


ensure_session_state()


# -----------------------------
# HELPERS
# -----------------------------

def safe_response(response):
    if not isinstance(response, dict):
        return {"blocks": [], "follow_up": []}

    blocks = response.get("blocks", [])
    follow_up = response.get("follow_up", [])

    if not isinstance(blocks, list):
        blocks = []

    if not isinstance(follow_up, list):
        follow_up = []

    return {
        "blocks": blocks,
        "follow_up": follow_up
    }


def render_block(block):
    if not isinstance(block, dict):
        return

    heading = str(block.get("heading", "")).strip()
    block_type = str(block.get("type", "paragraph")).strip().lower()
    content = str(block.get("content", "")).strip()
    items = block.get("items", [])

    if not isinstance(items, list):
        items = []

    cleaned_items = [str(item).strip() for item in items if str(item).strip()]

    if not heading and not content and not cleaned_items:
        return

    if heading:
        st.markdown(f"### {heading}")

    if block_type == "paragraph":
        if content:
            st.markdown(content)

    elif block_type == "bullets":
        if content:
            st.markdown(content)

        for item in cleaned_items:
            st.markdown(f"- {item}")

    elif block_type == "quote":
        if content:
            st.info(content)

    else:
        if content:
            st.markdown(content)

        for item in cleaned_items:
            st.markdown(f"- {item}")


def render_follow_up(follow):
    if not isinstance(follow, list) or not follow:
        return

    st.markdown("#### You might also want to explore")

    for f in follow:
        if not isinstance(f, dict):
            continue

        question = str(f.get("question", "")).strip()
        why = str(f.get("why", "")).strip()

        if not question:
            continue

        st.markdown(f"**• {question}**")
        if why:
            st.caption(why)


def render_debug_state(state):
    if not st.session_state.show_debug:
        return

    if not isinstance(state, dict):
        with st.expander("Agent debug", expanded=False):
            st.error("Debug state is not a valid dictionary.")
        return

    with st.expander("Agent debug", expanded=False):
        st.markdown("### Plan")
        st.json(state.get("plan", {}))

        st.markdown("### Action plan")
        st.json(state.get("action_plan", []))

        st.markdown("### Action history")
        st.json(state.get("action_history", []))

        st.markdown("### Observations")
        st.json(state.get("observations", []))

        st.markdown("### Retrieval stats")
        st.json({
            "task_type": state.get("task_type"),
            "goal": state.get("goal"),
            "current_step": state.get("current_step"),
            "memory_hits": len(state.get("memory_hits", [])),
            "used_subqueries": state.get("used_subqueries", []),
            "retrieved_passages": len(state.get("retrieved_passages", [])),
            "web_results": len(state.get("web_results", [])),
            "chat_history_turns": len(state.get("chat_history", [])) if isinstance(state.get("chat_history", []), list) else 0,
            "web_result_titles": [
                str(x.get("title", "")).strip()
                for x in state.get("web_results", [])[:5]
                if isinstance(x, dict)
            ]
        })


def get_current_chat_history():
    video_url = st.session_state.loaded_video_url
    if not video_url:
        return []

    if video_url not in st.session_state.chat_histories:
        st.session_state.chat_histories[video_url] = []

    history = st.session_state.chat_histories.get(video_url, [])
    if not isinstance(history, list):
        st.session_state.chat_histories[video_url] = []
        return []

    return history


def append_chat_turn(video_url, user_query, response):
    if not video_url:
        return

    if video_url not in st.session_state.chat_histories:
        st.session_state.chat_histories[video_url] = []

    st.session_state.chat_histories[video_url].append({
        "user": str(user_query),
        "assistant": safe_response(response)
    })


def render_chat_turn(turn):
    if not isinstance(turn, dict):
        return

    user_text = str(turn.get("user", "")).strip()
    response = safe_response(turn.get("assistant", {}))

    with st.chat_message("user"):
        st.write(user_text)

    with st.chat_message("assistant"):
        for block in response.get("blocks", []):
            render_block(block)

        render_follow_up(response.get("follow_up", []))


# -----------------------------
# SIDEBAR VIDEO LOADER
# -----------------------------

with st.sidebar:
    st.subheader("Video")

    yt_url = st.text_input(
        "YouTube URL",
        value=st.session_state.yt_url
    )

    st.session_state.show_debug = st.checkbox(
        "Show agent debug",
        value=st.session_state.show_debug
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Load Video"):
            cleaned_url = str(yt_url).strip()

            if not cleaned_url:
                st.error("Please enter a YouTube URL first.")
            else:
                try:
                    st.session_state.db = lch.create_vector_db_from_youtube_url(cleaned_url)
                    st.session_state.yt_url = cleaned_url
                    st.session_state.loaded_video_url = cleaned_url

                    if cleaned_url not in st.session_state.chat_histories:
                        st.session_state.chat_histories[cleaned_url] = []

                    st.success("Video loaded successfully")
                except Exception as e:
                    st.error(f"Failed to load video: {e}")

    with col2:
        if st.button("Clear Chat"):
            current_video = st.session_state.loaded_video_url
            if current_video:
                st.session_state.chat_histories[current_video] = []
                st.success("Chat cleared for this video")
            else:
                st.error("No loaded video to clear chat for.")

    if st.session_state.loaded_video_url:
        st.caption("Currently loaded video:")
        st.code(st.session_state.loaded_video_url, language=None)


# -----------------------------
# CHAT HISTORY RENDER
# -----------------------------

history = get_current_chat_history()

for turn in history:
    render_chat_turn(turn)


# -----------------------------
# CHAT INPUT
# -----------------------------

query = st.chat_input("Ask something about the loaded video")

if query:
    clean_query = str(query).strip()

    if not clean_query:
        st.stop()

    if st.session_state.db is None or not st.session_state.loaded_video_url:
        st.error("Please load a YouTube video first.")
    else:
        current_video = st.session_state.loaded_video_url
        current_history = get_current_chat_history()

        with st.chat_message("user"):
            st.write(clean_query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                state = lch.run_agent(
                    st.session_state.db,
                    clean_query,
                    chat_history=current_history
                )

            response = safe_response(state.get("final", {}))

            for block in response.get("blocks", []):
                render_block(block)

            render_follow_up(response.get("follow_up", []))
            render_debug_state(state)

        append_chat_turn(current_video, clean_query, response)

# import streamlit as st
# import langchain_helper as lch

# st.set_page_config(page_title="YouTube Research Agent")
# st.title("YouTube Research Agent")


# # -----------------------------
# # SESSION STATE
# # -----------------------------

# if "db" not in st.session_state:
#     st.session_state.db = None

# if "yt_url" not in st.session_state:
#     st.session_state.yt_url = ""

# if "loaded_video_url" not in st.session_state:
#     st.session_state.loaded_video_url = ""

# if "chat_histories" not in st.session_state:
#     st.session_state.chat_histories = {}


# # -----------------------------
# # HELPERS
# # -----------------------------

# def render_block(block):
#     heading = str(block.get("heading", "")).strip()
#     block_type = str(block.get("type", "paragraph")).strip().lower()
#     content = str(block.get("content", "")).strip()
#     items = block.get("items", [])

#     if not isinstance(items, list):
#         items = []

#     cleaned_items = [str(item).strip() for item in items if str(item).strip()]

#     if not heading and not content and not cleaned_items:
#         return

#     if heading:
#         st.markdown(f"### {heading}")

#     if block_type == "paragraph":
#         if content:
#             st.write(content)

#     elif block_type == "bullets":
#         if content:
#             st.write(content)
#         for item in cleaned_items:
#             st.markdown(f"- {item}")

#     elif block_type == "quote":
#         if content:
#             st.info(content)

#     else:
#         if content:
#             st.write(content)
#         for item in cleaned_items:
#             st.markdown(f"- {item}")

# def render_follow_up(follow):
#     if follow:
#         st.markdown("#### You might also want to explore")
#         for f in follow:
#             st.markdown(f"**• {f['question']}**")
#             if f.get("why"):
#                 st.caption(f["why"])


# def get_current_chat_history():
#     video_url = st.session_state.loaded_video_url
#     if not video_url:
#         return []

#     if video_url not in st.session_state.chat_histories:
#         st.session_state.chat_histories[video_url] = []

#     return st.session_state.chat_histories[video_url]


# def append_chat_turn(video_url, user_query, response):
#     if video_url not in st.session_state.chat_histories:
#         st.session_state.chat_histories[video_url] = []

#     st.session_state.chat_histories[video_url].append({
#         "user": user_query,
#         "assistant": response
#     })


# # -----------------------------
# # SIDEBAR VIDEO LOADER
# # -----------------------------

# with st.sidebar:
#     st.subheader("Video")

#     yt_url = st.text_input(
#         "YouTube URL",
#         value=st.session_state.yt_url
#     )

#     col1, col2 = st.columns(2)

#     with col1:
#         if st.button("Load Video"):
#             try:
#                 st.session_state.db = lch.create_vector_db_from_youtube_url(yt_url)
#                 st.session_state.yt_url = yt_url
#                 st.session_state.loaded_video_url = yt_url

#                 if yt_url not in st.session_state.chat_histories:
#                     st.session_state.chat_histories[yt_url] = []

#                 st.success("Video loaded successfully")
#             except Exception as e:
#                 st.error(f"Failed to load video: {e}")

#     with col2:
#         if st.button("Clear Chat"):
#             current_video = st.session_state.loaded_video_url
#             if current_video:
#                 st.session_state.chat_histories[current_video] = []
#                 st.success("Chat cleared for this video")

#     if st.session_state.loaded_video_url:
#         st.caption("Currently loaded video:")
#         st.code(st.session_state.loaded_video_url, language=None)


# # -----------------------------
# # CHAT HISTORY RENDER
# # -----------------------------

# history = get_current_chat_history()

# for turn in history:
#     with st.chat_message("user"):
#         st.write(turn["user"])

#     with st.chat_message("assistant"):
#         response = turn["assistant"]

#         for block in response.get("blocks", []):
#             render_block(block)

#         render_follow_up(response.get("follow_up", []))


# # -----------------------------
# # CHAT INPUT
# # -----------------------------

# query = st.chat_input("Ask something about the loaded video")

# if query:
#     if st.session_state.db is None or not st.session_state.loaded_video_url:
#         st.error("Please load a YouTube video first.")
#     else:
#         current_video = st.session_state.loaded_video_url

#         # Show user message immediately
#         with st.chat_message("user"):
#             st.write(query)

#         # Generate and show assistant response
#         with st.chat_message("assistant"):
#             with st.spinner("Thinking..."):
#                 state = lch.run_agent(st.session_state.db, query)

#             response = state.get("final", {})

#             for block in response.get("blocks", []):
#                 render_block(block)

#             render_follow_up(response.get("follow_up", []))

#         # Save turn to per-video history
#         append_chat_turn(current_video, query, response)


# import streamlit as st
# import langchain_helper as lch

# st.set_page_config(page_title="YouTube Assistant", layout="wide")
# st.title("YouTube Assistant")


# def render_block(block: dict):
#     block_type = block.get("type", "paragraph")
#     heading = block.get("heading", "")
#     content = block.get("content", "")
#     items = block.get("items", [])

#     if heading:
#         st.subheader(heading)

#     if block_type == "paragraph":
#         if content:
#             st.write(content)

#     elif block_type == "bullets":
#         if items:
#             for item in items:
#                 st.markdown(f"- {item}")
#         elif content:
#             st.write(content)

#     elif block_type == "quote":
#         if content:
#             st.info(content)

#     else:
#         # Safe fallback for any unexpected type
#         if content:
#             st.write(content)
#         if items:
#             for item in items:
#                 st.markdown(f"- {item}")


# with st.sidebar:
#     with st.form(key="my_form"):
#         youtube_url = st.text_area(
#             label="What is the YouTube video URL?",
#             placeholder="Paste the YouTube URL here"
#         )

#         query = st.text_area(
#             label="Ask me about the video",
#             placeholder="Ask a question about the video",
#             key="query"
#         )

#         show_debug = st.checkbox(
#             "Show debug retrieval info",
#             value=False
#         )

#         submit_button = st.form_submit_button(label="Submit")


# if submit_button and query and youtube_url:
#     try:
#         db = lch.create_vector_db_from_youtube_url(youtube_url)
#         response, docs = lch.get_response_from_query(db, query)

#         blocks = response.get("blocks", [])

#         if blocks:
#             for block in blocks:
#                 render_block(block)
#         else:
#             st.warning("No response blocks were returned.")

#         if show_debug:
#             with st.expander("Debug: retrieved passages"):
#                 for i, doc in enumerate(docs, start=1):
#                     st.markdown(f"**Passage {i}**")
#                     st.write(doc.page_content)
#                     st.divider()

#     except Exception as e:
#         st.error(f"Something went wrong: {e}")

# import langchain_helper as lch
# import streamlit as st

# st.set_page_config(page_title="YouTube Assistant", layout="wide")
# st.title("YouTube Assistant")

# with st.sidebar:
#     with st.form(key="my_form"):
#         youtube_url = st.text_area(
#             label="What is the YouTube video URL?",
#             placeholder="Paste the YouTube URL here"
#         )

#         query = st.text_area(
#             label="Ask me about the video",
#             placeholder="Ask a question about the video",
#             key="query"
#         )

#         submit_button = st.form_submit_button(label="Submit")

# if submit_button and query and youtube_url:
#     try:
#         db = lch.create_vector_db_from_youtube_url(youtube_url)
#         response, docs = lch.get_response_from_query(db, query)

#         st.subheader("Direct Answer")
#         st.write(response.get("direct_answer", "No answer returned."))

#         st.subheader("Key Points")
#         key_points = response.get("key_points", [])
#         if key_points:
#             for point in key_points:
#                 st.markdown(f"- {point}")
#         else:
#             st.write("No key points returned.")

#         st.subheader("Evidence")
#         evidence = response.get("evidence", [])
#         if evidence:
#             for item in evidence:
#                 st.markdown(f"- {item}")
#         else:
#             st.write("No evidence returned.")

#         st.subheader("Uncertainty")
#         st.write(response.get("uncertainty", "No uncertainty information returned."))

#         with st.expander("Retrieved Transcript Chunks"):
#             for i, doc in enumerate(docs, start=1):
#                 st.markdown(f"**Chunk {i}**")
#                 st.write(doc.page_content)
#                 st.divider()

#     except Exception as e:
#         st.error(f"Something went wrong: {e}")


# import langchain_helper as lch
# import streamlit as st
# import textwrap



# st.title("YouTube Assistant")

# with st.sidebar:
#     with st.form(key='my_form'):
#         youtube_url = st.sidebar.text_area(
#             label="What is the YouTube video URL?",
#             max_chars=50
#             )
#         query = st.sidebar.text_area(
#             label="Ask me about the video?",
#             max_chars=50,
#             key="query"
#             )
#         submit_button = st.form_submit_button(label='Submit')

# if query and youtube_url:
#     db = lch.create_vector_db_from_youtube_url(youtube_url)

#     response, docs = lch.get_response_from_query(db, query)

#     st.subheader("Answer:")
#     st.text(textwrap.fill(response, width=85))