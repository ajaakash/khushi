import sys
from config import POLICY_TEXT, REQUESTS
from knowledge import chunk_policy, build_index, make_embedder, make_llm
from tools import LeaveDesk
from agents import PolicyAgent, ActionAgent, Coordinator, summarize


def build_app():

    llm = make_llm()
    embedder = make_embedder()

    chunks = chunk_policy(POLICY_TEXT)

    index = build_index(chunks, embedder)
    print("Indexed chunks:", len(index))

    desk = LeaveDesk()

    policy_agent = PolicyAgent(
        llm=llm,
        embedder=embedder,
        index=index,
    )

    action_agent = ActionAgent(
        llm=llm,
        desk=desk,
    )

    coordinator = Coordinator(
        policy_agent=policy_agent,
        action_agent=action_agent,
    )

    return coordinator, desk


def main():

    if "--check" in sys.argv:
        llm = make_llm()
        reply = llm.invoke("Reply with exactly: OCI Generative AI is working.")
        print(reply.content)

        embedder = make_embedder()
        print("Embedding size:", len(embedder.embed_query("hello")))
        return

    coordinator, desk = build_app()

    results = []

    if "--interactive" in sys.argv:
        while True:
            request = input("Leave request (or exit): ")

            if request.strip().lower() in ("", "exit", "quit"):
                break

            result = coordinator.process(request)

            print()
            print("Request:", result["request"])
            print(f'[{result["agent"]}] {result["status"]}')
            print("Answer:", result["answer"])

    else:
        for request in REQUESTS:
            result = coordinator.process(request)
            results.append(result)

            print()
            print("Request:", result["request"])
            print(f'[{result["agent"]}] {result["status"]}')
            print("Answer:", result["answer"])

        print()
        print("Summary:", summarize(results))
        print("Leaves:", desk.leaves)
        print("A2A messages:", len(coordinator.log))


if __name__ == "__main__":
    main()
