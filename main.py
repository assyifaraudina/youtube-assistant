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

        append_chat_turn(current_video, clean_query, response)