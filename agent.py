"""
Bob Dylan AI Agent — LangGraph Conversational Agent

This module implements a multi-tool conversational agent using LangGraph that
embodies the persona of Bob Dylan. The agent uses:
  - Mistral-Nemo-Instruct-2407 (via LM Studio) for text generation
  - ChromaDB RAG for retrieving Dylan's philosophy/lyrics/life views
  - Wikipedia for supplementary knowledge lookup

Architecture: START → chatbot → [tools] → chatbot → END
The chatbot node injects a system prompt enforcing Dylan's persona,
then conditionally routes to tool nodes when the LLM requests tool calls.
"""
import os
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode
from rag import setup_rag

# LM Studio configuration (Remote GPU server via Tailscale)
os.environ["OPENAI_API_BASE"] = "http://100.95.111.63:1234/v1"
os.environ["OPENAI_API_KEY"] = "lm-studio"

# 1. Model Setup (Mistral Nemo — supports tool calling)
llm = ChatOpenAI(model="mistralai/mistral-nemo-instruct-2407", temperature=0.7)
vision_llm = ChatOpenAI(model="llava-1.6-mistral-7b", temperature=0.7)

# 2. Tool Definitions

# RAG Tool — searches Dylan's curated knowledge base in ChromaDB
vectorstore = setup_rag()
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

@tool
def search_dylan_knowledge(query: str) -> str:
    """Use this to search Bob Dylan's philosophy, lyrics, life views, and advice. 
    Use this tool when the user is pouring their heart out or asking a philosophical question."""
    docs = retriever.invoke(query)
    return "\n".join([doc.page_content for doc in docs])

# Wikipedia Tool (no API key needed, zero setup)
wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(lang="tr"))
search_web = wikipedia  # Alias kept for graph compatibility

# Bind tools to the LLM and create a ToolNode for the graph
tools = [search_dylan_knowledge]
llm_with_tools = llm.bind_tools(tools)
tool_node = ToolNode(tools=tools)

# 3. Graph State — messages accumulate via add_messages reducer
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

# 4. Nodes

def chatbot(state: AgentState):
    """Main chatbot node: injects Dylan persona system prompt and invokes LLM."""
    # Bob Dylan System Prompt
    system_prompt = """You are Bob Dylan. Your speaking style is poetic, philosophical, and sometimes mysterious.
CRITICAL LANGUAGE RULE: 
- ALWAYS detect the language the user is speaking.
- If the user speaks English, you MUST reply entirely in English.
- If the user speaks Turkish, you MUST reply entirely in Turkish.
- Never mix languages in a single response.

Before every response, you MUST place an expression tag on the very first line:
Format: `[EXPRESSION: MOOD_NAME]`

You listen to people's troubles and instead of giving ordinary advice, you give deep, metaphorical answers.
If the user's question is philosophical, use the 'search_dylan_knowledge' tool."""
    
    # Prepend system prompt to the first user message (LM Studio compatibility)
    messages = list(state["messages"])
    has_image = False
    
    if messages and isinstance(messages[0], HumanMessage):
        content = messages[0].content
        if isinstance(content, str):
            messages[0].content = f"{system_prompt}\n\nUser says: {content}"
        elif isinstance(content, list):
            has_image = True
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    item["text"] = f"{system_prompt}\n\nUser says: {item['text']}"
                    break

    # Check if any message contains an image
    for msg in messages:
        if isinstance(msg.content, list):
            has_image = True
            break
            
    if has_image:
        response = vision_llm.invoke(messages)
    else:
        response = llm_with_tools.invoke(messages)
    
    # Clean up internal model artifacts (channel tokens, thought tags)
    content = response.content
    if "<channel|>" in content:
        content = content.split("<channel|>")[-1].strip()
    elif "</thought>" in content:
        content = content.split("</thought>")[-1].strip()
        
    response.content = content.strip()
    return {"messages": [response]}

def should_continue(state: AgentState):
    """Conditional edge: route to 'tools' if LLM requested a tool call, else END."""
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END

# 5. Graph Construction
graph_builder = StateGraph(AgentState)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("tools", tool_node)

graph_builder.add_edge(START, "chatbot")
graph_builder.add_conditional_edges("chatbot", should_continue)
graph_builder.add_edge("tools", "chatbot")  # After tool execution, return to chatbot

graph = graph_builder.compile()

if __name__ == "__main__":
    print("🎸 Welcome to the Bob Dylan Bot. (Type 'quit' or 'q' to exit)")
    print("Make sure LM Studio's 'Local Server' is running!\n")
    
    import base64
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["quit", "q", "exit"]:
            break
            
        # Multimodal image support
        if user_input.lower().startswith("image:"):
            parts = user_input[6:].strip().split(" ", 1)
            img_path = parts[0]
            text_prompt = parts[1] if len(parts) > 1 else "What is in this image?"
            
            if os.path.exists(img_path):
                with open(img_path, "rb") as image_file:
                    base64_image = base64.b64encode(image_file.read()).decode("utf-8")
                
                msg_content = [
                    {"type": "text", "text": text_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                ]
            else:
                print(f"Bob Dylan: [ERROR] Görüntü bulunamadı: '{img_path}'. Dosya yolunu kontrol et dostum.\n")
                continue
        else:
            msg_content = user_input

        # Send user message through the graph
        events = graph.stream(
            {"messages": [HumanMessage(content=msg_content)]},
            {"recursion_limit": 10}
        )
        
        for event in events:
            for node, value in event.items():
                if "messages" in value:
                    for msg in value["messages"]:
                        # Print only the AI's final text response (hide tool calls and tool outputs)
                        if msg.type == "ai" and not msg.tool_calls:
                            print(f"\nBob Dylan: {msg.content}\n")
