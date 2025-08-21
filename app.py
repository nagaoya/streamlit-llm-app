import os
from dotenv import load_dotenv
import streamlit as st

# --- LangChain ---
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()  # .env の読み込み（OPENAI_API_KEY を利用）

# =========================
# ユーティリティ関数
# =========================
def ask_expert(user_text: str, expert_choice: str) -> str:
    """入力テキストと専門家選択を受け取り、LLMの回答文字列を返す"""
    system_messages = {
        "A": (
            "あなたは経験豊富な『栄養士』です。"
            "科学的根拠に配慮しつつ、初心者にも分かりやすく、"
            "必要なら具体的な食材や分量の例を挙げて助言してください。"
        ),
        "B": (
            "あなたは効率重視の『旅行プランナー』です。"
            "予算や移動時間を意識した現実的なプランを提案し、"
            "候補や代替案も簡潔に提示してください。"
        ),
    }
    system_msg = system_messages.get(expert_choice, system_messages["A"])

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_msg),
            ("human", "{question}"),
        ]
    )

    # LLM（Lesson8 を想定し LangChain の標準的な組み方）
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    chain = prompt | llm | StrOutputParser()

    return chain.invoke({"question": user_text})


# =========================
# Streamlit UI
# =========================
st.set_page_config(page_title="LangChain LLM Demo", page_icon="🤖", layout="centered")

st.title("🤖 シンプル LLM アプリ（LangChain + Streamlit）")

with st.expander("このアプリについて / 操作方法", expanded=True):
    st.markdown(
        """
**概要**  
- 入力フォームに質問やお題を記入し、**A/B の専門家モード**を選んで送信すると、  
  選択した専門家として LLM が回答します（LangChain を使用）。

**操作方法**  
1. 画面の *専門家を選ぶ* で **A（栄養士）** または **B（旅行プランナー）** を選択  
2. テキストエリアに質問を入力  
3. **送信** ボタンを押すと結果が表示

**セットアップ**  
- ルートに `.env` を置き `OPENAI_API_KEY=あなたのAPIキー` を設定  
- 必要パッケージ例：  
  `streamlit`, `python-dotenv`, `langchain`, `langchain-openai`
        """
    )

expert_choice = st.radio(
    "専門家を選ぶ",
    options=["A", "B"],
    index=0,
    format_func=lambda x: "A：栄養士" if x == "A" else "B：旅行プランナー",
    horizontal=True,
)

with st.form("qa_form"):
    user_text = st.text_area("質問 / お題（1つの入力フォーム）", height=140, placeholder="例：1週間で健康的に体重を1kg落とす食事例を教えて など")
    submitted = st.form_submit_button("送信")

# 送信ハンドリング
if submitted:
    if not user_text.strip():
        st.warning("テキストを入力してください。")
    elif not os.getenv("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY が見つかりません。.env を確認してください。")
    else:
        with st.spinner("LLM に問い合わせ中…"):
            try:
                answer = ask_expert(user_text, expert_choice)
                st.subheader("回答")
                st.markdown(answer)
            except Exception as e:
                st.error(f"エラーが発生しました: {e}")