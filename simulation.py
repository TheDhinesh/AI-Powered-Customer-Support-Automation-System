import time
from support_graph import build_graph
import db_manager

# Definitions of the 5 Demonstration Queries from the PDF
DEMO_QUERIES = [
    {
        "id": 1,
        "query": "What are the pricing plans available for your software?",
        "expected": "Sales - Pricing Guide retrieval"
    },
    {
        "id": 2,
        "query": "I forgot my account password.",
        "expected": "Account - FAQ password reset retrieval"
    },
    {
        "id": 3,
        "query": "My application crashes whenever I upload a file.",
        "expected": "Technical Support - Technical Manual upload error retrieval"
    },
    {
        "id": 4,
        "query": "I need a refund for my annual subscription.",
        "expected": "Billing - Requires Human Approval (Refund Policy)"
    },
    {
        "id": 5,
        "query": "What was my previous support issue?",
        "expected": "Memory recall - SQL database retrieval"
    }
]

CUSTOMER_ID = "david_99"

def run_query_simulation(graph, query_data):
    query_id = query_data["id"]
    query_text = query_data["query"]
    expected_path = query_data["expected"]
    
    print("\n" + "="*80)
    print(f"RUNNING DEMO QUERY {query_id}: '{query_text}'")
    print(f"Expected Behavior: {expected_path}")
    print("="*80)
    
    # Configuration thread ID for checkpointer
    config = {"configurable": {"thread_id": CUSTOMER_ID}}
    
    # State inputs
    inputs = {
        "customer_id": CUSTOMER_ID,
        "query": query_text,
        "history": [],
        "requires_approval": False,
        "approved": None,
        "feedback": None,
        "escalation_reason": None
    }
    
    # Stream events from graph execution
    events = graph.stream(inputs, config, stream_mode="values")
    
    last_state = None
    for event in events:
        last_state = event
        
    # Check if we were interrupted at the human_approval node
    state_snapshot = graph.get_state(config)
    
    if state_snapshot.next:
        # We hit a breakpoint!
        print("\n" + "!"*80)
        print("!!! LANGGRAPH INTERRUPT: HUMAN-IN-THE-LOOP APPROVAL REQUIRED !!!")
        print("!"*80)
        print(f"Customer Query: {state_snapshot.values.get('query')}")
        print(f"Department:     {state_snapshot.values.get('department')}")
        print(f"Escalation:     {state_snapshot.values.get('escalation_reason')}")
        print(f"Draft Response: {state_snapshot.values.get('response')}")
        print("-" * 80)
        
        # Interactive prompting for approval
        while True:
            decision = input("Approve this request? (yes/no): ").strip().lower()
            if decision in ["yes", "y", "no", "n"]:
                approved = decision in ["yes", "y"]
                break
            print("Please enter 'yes' or 'no'.")
            
        feedback = input("Provide supervisor comments/feedback (optional): ").strip()
        if not feedback:
            feedback = "Approved by supervisor." if approved else "Rejected: does not meet policy criteria."
            
        print("\n[Simulation] Updating state with human supervisor decision...")
        # Update graph state with the decision
        graph.update_state(
            config,
            {
                "approved": approved,
                "feedback": feedback
            },
            as_node="human_approval"
        )
        
        print("[Simulation] Resuming graph execution...")
        # Resume graph execution
        events_resume = graph.stream(None, config, stream_mode="values")
        for event in events_resume:
            last_state = event
            
    # Final output
    print("\n" + "="*80)
    print("QUERY EXECUTION COMPLETE")
    print("="*80)
    print(f"Intent Classified: {last_state.get('intent')}")
    print(f"Agent Department:  {last_state.get('department')}")
    print(f"Requires Approval: {last_state.get('requires_approval')}")
    if last_state.get('requires_approval'):
        print(f"Human Decision:    {'APPROVED' if last_state.get('approved') else 'REJECTED'}")
        print(f"Human Feedback:    {last_state.get('feedback')}")
    print(f"\nFinal Response sent to Customer:\n")
    print(last_state.get("response"))
    print("="*80)
    time.sleep(1)

def main():
    print("="*80)
    print("ABC TECHNOLOGIES - CUSTOMER SUPPORT GRAPH SIMULATION")
    print("="*80)
    
    # 1. Initialize SQLite Database
    db_manager.init_db()
    db_manager.clear_history()  # Reset history for a clean demo run
    
    # 2. Build and compile the LangGraph
    print("[Simulation] Compiling support workflow...")
    graph = build_graph()
    print("[Simulation] Workflow compiled successfully.")
    
    # 3. Iterate through all 5 demo queries
    for q_data in DEMO_QUERIES:
        run_query_simulation(graph, q_data)
        
    print("\nAll 5 queries processed successfully. Simulation completed.")

if __name__ == "__main__":
    main()
