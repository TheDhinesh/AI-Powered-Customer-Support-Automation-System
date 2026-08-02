from typing import TypedDict, List, Dict, Any, Optional
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
import re

# Import local helpers
from rag_pipeline import RAGPipeline
import db_manager

# Define the Agent State schema
class AgentState(TypedDict):
    customer_id: str
    query: str
    intent: Optional[str]
    department: Optional[str]
    retrieved_context: Optional[str]
    response: Optional[str]            # Holds the draft/final response
    requires_approval: bool
    approved: Optional[bool]           # Set by human approval (True/False)
    feedback: Optional[str]            # Supervisor feedback
    escalation_reason: Optional[str]

# Initialize LLM (local Ollama model)
llm = ChatOllama(model="qwen2.5:3b", temperature=0)

# Initialize RAG Pipeline
rag = RAGPipeline()

# ----------------- Nodes -----------------

def classify_intent_node(state: AgentState) -> Dict[str, Any]:
    """Node that categorizes customer queries into departments or memory recall."""
    query = state["query"]
    print(f"\n[Node: Classify Intent] Analyzing query: '{query}'")
    
    # Query 5 specific helper rule (to ensure perfect memory recall routing)
    if "previous" in query.lower() or "before" in query.lower() or "history" in query.lower() or "last time" in query.lower():
        print("[Intent Classifier] Rule matched: MemoryRecall")
        return {"intent": "MemoryRecall"}

    prompt = f"""You are a customer support routing assistant at ABC Technologies.
Classify the following query into exactly one of these departments:
- Sales: for product info, pricing plans, subscription tiers.
- Technical: for bugs, crashes, error messages, installation, upload failures.
- Billing: for payments, invoices, refunds, billing cycles.
- Account: for password resets, profile settings, credentials.

Query: "{query}"

Respond with ONLY the department name (Sales, Technical, Billing, or Account). Do not write any other words or punctuation.
"""
    response = llm.invoke(prompt)
    intent = response.content.strip().replace(".", "").replace('"', '').strip()
    
    # Fallback/validation checks
    valid_intents = ["Sales", "Technical", "Billing", "Account", "MemoryRecall"]
    matched = None
    for vi in valid_intents:
        if vi.lower() in intent.lower():
            matched = vi
            break
            
    if not matched:
        # Default fallback rules
        if "pricing" in query.lower() or "price" in query.lower() or "plan" in query.lower():
            matched = "Sales"
        elif "crash" in query.lower() or "error" in query.lower() or "fail" in query.lower() or "upload" in query.lower():
            matched = "Technical"
        elif "refund" in query.lower() or "cancel" in query.lower():
            matched = "Billing"
        elif "password" in query.lower() or "reset" in query.lower() or "close" in query.lower() or "profile" in query.lower():
            matched = "Account"
        else:
            matched = "Technical"
            
    print(f"[Intent Classifier] Classified intent as: {matched}")
    return {"intent": matched}


def sales_agent_node(state: AgentState) -> Dict[str, Any]:
    """Node handling Sales Support queries using the Pricing Guide."""
    query = state["query"]
    print("\n[Node: Sales Agent] Retrieving pricing context and formulating response...")
    
    # Retrieve context
    context = rag.retrieve(query, department="Sales")
    
    prompt = f"""You are a Sales Support specialist at ABC Technologies.
Answer the customer's query using the following pricing guide. If the information is not present, politely say so.

Pricing Guide:
{context}

Query: "{query}"

Write a concise, professional response.
"""
    response = llm.invoke(prompt)
    
    return {
        "department": "Sales",
        "retrieved_context": context,
        "response": response.content.strip(),
        "requires_approval": False
    }


def technical_agent_node(state: AgentState) -> Dict[str, Any]:
    """Node handling Technical Support queries using the Technical Manual."""
    query = state["query"]
    print("\n[Node: Technical Support Agent] Retrieving technical context and formulating response...")
    
    # Retrieve context
    context = rag.retrieve(query, department="Technical Support")
    
    prompt = f"""You are a Technical Support engineer at ABC Technologies.
Answer the customer's technical query using the following manual details.

Technical Manual:
{context}

Query: "{query}"

Write a troubleshooting-focused, clear, and polite response.
"""
    response = llm.invoke(prompt)
    
    return {
        "department": "Technical Support",
        "retrieved_context": context,
        "response": response.content.strip(),
        "requires_approval": False
    }


def billing_agent_node(state: AgentState) -> Dict[str, Any]:
    """Node handling Billing Support queries. Flags high-risk requests (refunds, cancellations)."""
    query = state["query"]
    print("\n[Node: Billing Agent] Retrieving policy context and formulating response...")
    
    # Retrieve context
    context = rag.retrieve(query, department="Billing")
    
    # Check for human approval criteria
    requires_approval = False
    reason = None
    query_lower = query.lower()
    
    if "refund" in query_lower:
        requires_approval = True
        reason = "Refund Request"
    elif "cancel" in query_lower:
        requires_approval = True
        reason = "Subscription Cancellation"
    elif "compensation" in query_lower or "credit" in query_lower:
        requires_approval = True
        reason = "Compensation Request"
        
    prompt = f"""You are a Billing Support agent at ABC Technologies.
Formulate a draft response to the customer's query using the company billing policies below.

Company Policies:
{context}

Query: "{query}"

Write a professional response explaining the requirements/policies.
"""
    response = llm.invoke(prompt)
    
    print(f"[Billing Agent] Draft response formulated. Requires human approval? {requires_approval} (Reason: {reason})")
    
    return {
        "department": "Billing",
        "retrieved_context": context,
        "response": response.content.strip(),
        "requires_approval": requires_approval,
        "escalation_reason": reason
    }


def account_agent_node(state: AgentState) -> Dict[str, Any]:
    """Node handling Account Support queries. Flags high-risk requests (account closure)."""
    query = state["query"]
    print("\n[Node: Account Agent] Retrieving account/FAQ context and formulating response...")
    
    # Retrieve context (can fetch from FAQ or Policy)
    context = rag.retrieve(query, department="Account")
    
    requires_approval = False
    reason = None
    query_lower = query.lower()
    
    if "close" in query_lower or "delete" in query_lower or "deactivate" in query_lower:
        requires_approval = True
        reason = "Account Closure Request"
        
    prompt = f"""You are an Account Support agent at ABC Technologies.
Answer the customer's query using the following credentials manual / FAQ context.

FAQ & Policies:
{context}

Query: "{query}"

Write a clear, supportive response.
"""
    response = llm.invoke(prompt)
    
    print(f"[Account Agent] Draft response formulated. Requires human approval? {requires_approval} (Reason: {reason})")
    
    return {
        "department": "Account",
        "retrieved_context": context,
        "response": response.content.strip(),
        "requires_approval": requires_approval,
        "escalation_reason": reason
    }


def memory_recall_node(state: AgentState) -> Dict[str, Any]:
    """Node retrieving the customer's last interaction from SQLite database."""
    customer_id = state["customer_id"]
    print(f"\n[Node: Memory Recall Agent] Accessing SQLite database history for '{customer_id}'...")
    
    # Retrieve history
    last_interaction = db_manager.get_last_interaction(customer_id)
    
    if last_interaction:
        response_text = f"Based on our database records, your previous support issue was:\n" \
                        f"Query: '{last_interaction['query']}'\n" \
                        f"Response: '{last_interaction['response']}'\n" \
                        f"Timestamp: {last_interaction['timestamp']} UTC"
    else:
        response_text = "I searched my database records but could not find any previous support queries associated with your account."
        
    print(f"[Memory Recall Agent] Found history? {last_interaction is not None}")
    
    return {
        "intent": "MemoryRecall",
        "department": "Memory Recall",
        "response": response_text,
        "requires_approval": False
    }

def human_approval_node(state: AgentState) -> Dict[str, Any]:
    """
    A placeholder node representing the human supervisor's review point.
    Since we configure LangGraph to break BEFORE this node, when we resume,
    this node runs. The approved/feedback flags are already set in state.
    """
    print(f"\n[Node: Human Approval] Reviewing decision:")
    print(f" - Reason: {state.get('escalation_reason')}")
    print(f" - Decision: {'Approved' if state.get('approved') else 'Rejected'}")
    print(f" - Feedback: {state.get('feedback')}")
    
    return {
        "approved": state.get("approved"),
        "feedback": state.get("feedback")
    }

def supervisor_agent_node(state: AgentState) -> Dict[str, Any]:
    """Supervisor agent that reviews, validates, and refines final response."""
    query = state["query"]
    draft_response = state["response"]
    context = state.get("retrieved_context") or "None"
    approved = state.get("approved")
    feedback = state.get("feedback")
    
    print("\n[Node: Supervisor Agent] Reviewing draft response...")
    
    prompt = f"""You are a Customer Support Supervisor at ABC Technologies.
Verify and polish the customer support draft answer. Make it sound warm, professional, and clear.

Customer Query: "{query}"
Retrieved Knowledge Base Context:
---
{context}
---
Draft Support Response: "{draft_response}"
Approval Status: {"Approved by Human Supervisor" if approved else "Rejected by Human Supervisor" if approved is False else "Not Applicable"}
Supervisor Feedback: "{feedback or 'None'}"

Instructions:
1. If the request was REJECTED by the human supervisor, write a polite notification informing the customer their request was not approved, referencing the supervisor's feedback, and explaining next steps.
2. If approved or not applicable, rewrite and polish the draft response to be extremely polite, clear, and helpful, ensuring all technical details are correct based ONLY on the context.
3. Output ONLY the final response text. No extra headers, commentary, or prefaces.
"""
    response = llm.invoke(prompt)
    final_response = response.content.strip()
    
    print(f"[Supervisor Agent] Response validated and refined successfully.")
    return {"response": final_response}
def save_to_db_node(state: AgentState) -> Dict[str, Any]:
    """Saves the completed interaction into the support_history SQLite database."""
    customer_id = state["customer_id"]
    query = state["query"]
    response = state["response"]
    
    # Save to SQLite db (excluding memory recall queries to avoid circular tracking)
    if state["intent"] != "MemoryRecall":
        db_manager.log_support_interaction(customer_id, query, response)
        
    return {"response": response}
# ----------------- Conditional Routers -----------------

def route_intent(state: AgentState) -> str:
    """Routes to the specialized department agent based on intent."""
    intent = state["intent"]
    if intent == "Sales":
        return "sales_agent"
    elif intent == "Technical":
        return "technical_agent"
    elif intent == "Billing":
        return "billing_agent"
    elif intent == "Account":
        return "account_agent"
    elif intent == "MemoryRecall":
        return "memory_recall_agent"
    return END

def route_approval(state: AgentState) -> str:
    """Routes either to human approval breakpoint or directly to the supervisor."""
    if state.get("requires_approval", False):
        return "human_approval"
    return "supervisor_agent"


# ----------------- Build the Graph -----------------

def build_graph():
    builder = StateGraph(AgentState)
    
    # Add Nodes
    builder.add_node("classify_intent", classify_intent_node)
    builder.add_node("sales_agent", sales_agent_node)
    builder.add_node("technical_agent", technical_agent_node)
    builder.add_node("billing_agent", billing_agent_node)
    builder.add_node("account_agent", account_agent_node)
    builder.add_node("memory_recall_agent", memory_recall_node)
    builder.add_node("human_approval", human_approval_node)
    builder.add_node("supervisor_agent", supervisor_agent_node)
    builder.add_node("save_to_db", save_to_db_node)
    
    # Set Entry Point
    builder.set_entry_point("classify_intent")
    
    # Intent Routing
    builder.add_conditional_edges(
        "classify_intent",
        route_intent,
        {
            "sales_agent": "sales_agent",
            "technical_agent": "technical_agent",
            "billing_agent": "billing_agent",
            "account_agent": "account_agent",
            "memory_recall_agent": "memory_recall_agent"
        }
    )
    
    # Connect agents to conditional approval router
    for agent in ["sales_agent", "technical_agent", "billing_agent", "account_agent", "memory_recall_agent"]:
        builder.add_conditional_edges(
            agent,
            route_approval,
            {
                "human_approval": "human_approval",
                "supervisor_agent": "supervisor_agent"
            }
        )
        
    # Flow from Human Approval to Supervisor
    builder.add_edge("human_approval", "supervisor_agent")
    
    # Flow from Supervisor to Save Database
    builder.add_edge("supervisor_agent", "save_to_db")
    
    # Finish Graph
    builder.add_edge("save_to_db", END)
    
    # Compile graph with a memory saver (required for human-in-the-loop breakpoints)
    memory = MemorySaver()
    compiled_graph = builder.compile(
        checkpointer=memory,
        interrupt_before=["human_approval"]
    )
    
    return compiled_graph

if __name__ == "__main__":
    db_manager.init_db()
    graph = build_graph()
    print("[LangGraph] Support workflow compiled successfully.")
