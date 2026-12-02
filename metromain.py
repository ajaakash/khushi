from config import SOURCE
from knowledge import chunk_rules, build_index, make_embedder, make_llm
from tools import CardDesk
from agents import InfoAgent, CardAgent, Coordinator, summarize
 
 
def load_rules():
    with open(SOURCE, "r", encoding="utf-8") as file:
        return file.read()
 
 
def build_app():
 
    llm = make_llm()
    embedder = make_embedder()
 
 
    rules_text = load_rules()
 
 
    chunks = chunk_rules(rules_text)
 
 
    index = build_index(chunks, embedder)
 
    # 5. Create metro card desk
    desk = CardDesk()
 
 
    info_agent = InfoAgent(
        llm=llm,
        embedder=embedder,
        index=index,
    )
 
    card_agent = CardAgent(
        llm=llm,
        desk=desk,
    )
 
  
    coordinator = Coordinator(
        info_agent=info_agent,
        card_agent=card_agent,
    )
 
    return coordinator
 
 
def main():
 
 
    coordinator = build_app()
 
    requests = [
        "MC-1001: What are the metro travel rules?",
        "MC-1001: Check my balance",
        "MC-1001: Recharge 200 rupees",
        "MC-1001: Check my balance",
    ]
 
    results = []
 
    for request in requests:
        result = coordinator.process(request)
        results.append(result)
 
        print("\n" + "=" * 60)
        print("Request :", result["request"])
        print("Agent   :", result["agent"])
        print("Status  :", result["status"])
        print("Answer  :", result["answer"])
 
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(summarize(results))
 
 
if __name__ == "__main__":
    main()
