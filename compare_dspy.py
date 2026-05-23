# intent_manual.py
# Without-DSPy manual prompt approach for intent detection.
# Imports DSPy approach from intent_dspy.py for side-by-side comparison.
#
# Run: python intent_manual.py
#
# Requires: intent_dspy.py in the same directory (your existing DSPy code)
#           GOOGLE_API_KEY environment variable set

import os
import re
import time
import json
import asyncio
import logging
from typing import Dict, Any

import litellm

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# Import shared components from your existing DSPy file
from intent_dspy import (
    UnifiedIntent,
    VALID_INTENTS,
    DOMAIN_CONTEXT,
    detect_user_intent as dspy_detect_user_intent,
)


# --------------------------------------------------
# MANUAL PROMPT TEMPLATE (without DSPy)
# --------------------------------------------------

MANUAL_PROMPT_TEMPLATE = """You are an intent classifier for a data chatbot.
Classify the user's query into exactly ONE intent category.
Respond ONLY with a valid JSON object. No explanation, no markdown, no extra text.

*** CRITICAL RULE ***
If the query is general knowledge, geography, politics, weather, sports, celebrities, trivia, or any non-data topic, classify as 'out_of_scope' REGARDLESS of conversation history. History does NOT change out_of_scope.

=== CATEGORIES (check in this order, first match wins) ===

1. 'greeting' -> Pure greetings only (hi, hello, good morning).

2. 'gratitude' -> Pure thank-you messages (thanks, thank you, that was helpful).

3. 'out_of_scope' -> General knowledge, chit-chat, non-data questions.
   Includes: geography, politics, weather, sports, celebrities, trivia, jokes, news.
   Examples: capital of countries, prime ministers, stock prices, weather, recipes.
   IMPORTANT: out_of_scope IGNORES conversation history. Even after 10 data queries, a general knowledge question is STILL out_of_scope.
   EXCEPTION: Platform identity/capability questions -> 'data_definitions'.
   EXCEPTION: Domain keywords (DCR, HCP, pipeline, merge, etc.) + causal language -> 'data_query'.

4. 'data_definitions' -> "What is X?", "define X" for domain terms, platform identity/capability.

5. 'follow_up_viz_change' -> ONLY changes chart type for previous data (e.g., "show as pie chart").

6. 'follow_up_data_query' -> Follow-up needing new data, filters, or reasoning about prior results.
   Also "why"/"how" questions about prior data results.

7. 'data_query' -> Requests for retrieving, calculating, comparing, or analyzing data from database.
   Mixed greeting + data question -> classify as data_query.

=== OUTPUT FORMAT ===
Respond with ONLY this JSON, nothing else:
{{"intent": "string", "chart_type": "string or null", "is_follow_up": boolean}}

=== EXAMPLES ===
Query: "How many HCP merge recommendations are pending?"
Output: {{"intent": "data_query", "chart_type": null, "is_follow_up": false}}

Query: "Give me a bar chart of pipeline runs by verdict."
Output: {{"intent": "data_query", "chart_type": "bar", "is_follow_up": false}}

Query: "Show me high-priority Veeva DCRs approaching SLA breach."
Output: {{"intent": "data_query", "chart_type": null, "is_follow_up": false}}

Query: "What needs my attention today?"
Output: {{"intent": "data_query", "chart_type": null, "is_follow_up": false}}

Query: "Which source systems are the least healthy right now?"
Output: {{"intent": "data_query", "chart_type": null, "is_follow_up": false}}

History: "Human: Show me all SUSPICIOUS pipeline verdicts this week."
Query: "What about FAILED ones?"
Output: {{"intent": "follow_up_data_query", "chart_type": null, "is_follow_up": true}}

History: "Human: Show DQ violations by table."
Query: "Why does IntegriChain have so many violations?"
Output: {{"intent": "follow_up_data_query", "chart_type": null, "is_follow_up": true}}

History: "Human: Show me pending HCP merge recommendations."
Query: "Show that as a pie chart."
Output: {{"intent": "follow_up_viz_change", "chart_type": "pie", "is_follow_up": true}}

Query: "What is a golden record?"
Output: {{"intent": "data_definitions", "chart_type": null, "is_follow_up": false}}

Query: "What is DataStewardshipAI?"
Output: {{"intent": "data_definitions", "chart_type": null, "is_follow_up": false}}

Query: "hi"
Output: {{"intent": "greeting", "chart_type": null, "is_follow_up": false}}

Query: "thanks, that was helpful"
Output: {{"intent": "gratitude", "chart_type": null, "is_follow_up": false}}

Query: "What is the capital of France?"
Output: {{"intent": "out_of_scope", "chart_type": null, "is_follow_up": false}}

Query: "Who is the prime minister of India?"
Output: {{"intent": "out_of_scope", "chart_type": null, "is_follow_up": false}}

Query: "What's the weather like today?"
Output: {{"intent": "out_of_scope", "chart_type": null, "is_follow_up": false}}

Query: "What is the stock price of Veeva Systems?"
Output: {{"intent": "out_of_scope", "chart_type": null, "is_follow_up": false}}

Query: "How's your day going?"
Output: {{"intent": "out_of_scope", "chart_type": null, "is_follow_up": false}}

History: "Human: Which pipelines failed? Human: Show DQ violations."
Query: "What is the capital of France?"
Output: {{"intent": "out_of_scope", "chart_type": null, "is_follow_up": false}}

History: "Human: How many HCP merges are pending? Human: give me total TRX"
Query: "Who is the prime minister of India?"
Output: {{"intent": "out_of_scope", "chart_type": null, "is_follow_up": false}}

=== DATA SCHEMA CONTEXT ===
{metadata_context}

=== CONVERSATION HISTORY ===
{chat_history}

=== CURRENT QUERY ===
{query}

REMINDER: If this is general knowledge (not about data/pipelines/DCRs/HCP/HCO), answer out_of_scope.
Respond with ONLY the JSON object:"""


# --------------------------------------------------
# JSON EXTRACTION (robust fallback)
# --------------------------------------------------

def _extract_json(text: str) -> dict:
    """Try multiple methods to extract JSON from LLM response."""
    # Method 1: Direct parse
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Method 2: Remove markdown
    cleaned = text.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Method 3: Regex for intent JSON
    match = re.search(r'\{[^{}]*"intent"[^{}]*\}', text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Method 4: Any JSON object
    match = re.search(r'\{.*?\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Fallback
    return {"intent": "data_query", "chart_type": None, "is_follow_up": False}


# --------------------------------------------------
# MANUAL INTENT DETECTION (without DSPy)
# --------------------------------------------------

def manual_detect_intent(query: str, chat_history: str = "") -> Dict[str, Any]:
    """Detect intent WITHOUT DSPy -- manual prompt + litellm + JSON parse."""

    prompt = MANUAL_PROMPT_TEMPLATE.format(
        query=query,
        chat_history=chat_history or "(none)",
        metadata_context=DOMAIN_CONTEXT,
    )

    # Count prompt tokens
    try:
        prompt_tokens = litellm.token_counter(model="gemini/gemini-flash-latest", text=prompt)
    except Exception:
        prompt_tokens = int(len(prompt.split()) * 1.3)

    # Call Gemini via litellm (max_tokens=100 to force concise JSON)
    start = time.time()
    response = litellm.completion(
        model="gemini/gemini-flash-latest",
        messages=[{"role": "user", "content": prompt}],
        api_key=os.environ.get("GOOGLE_API_KEY"),
        temperature=0.0,
        max_tokens=100,
    )
    latency = time.time() - start

    # Extract raw response
    raw = response.choices[0].message.content.strip()
    print(f"  [Manual raw response]: {raw[:200]}")

    # Parse JSON with robust fallback
    intent_data = _extract_json(raw)

    # Get tokens from API response
    usage = response.usage if hasattr(response, "usage") else None
    if usage:
        prompt_tokens = getattr(usage, "prompt_tokens", prompt_tokens)
        completion_tokens = getattr(usage, "completion_tokens", 0)
        total_tokens = getattr(usage, "total_tokens", 0)
    else:
        try:
            completion_tokens = litellm.token_counter(model="gemini/gemini-flash-latest", text=raw)
        except Exception:
            completion_tokens = int(len(raw.split()) * 1.3)
        total_tokens = prompt_tokens + completion_tokens

    # Normalize fields
    intent = intent_data.get("intent", "data_query").strip().lower()
    if intent not in VALID_INTENTS:
        intent = "data_query"

    chart_type = intent_data.get("chart_type", None)
    if chart_type is not None:
        chart_type = str(chart_type).strip().lower()
        if chart_type in ("none", "null", "n/a", ""):
            chart_type = None

    is_follow_up = bool(intent_data.get("is_follow_up", False))

    return {
        "result": UnifiedIntent(intent=intent, chart_type=chart_type, is_follow_up=is_follow_up),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "latency": latency,
    }


# --------------------------------------------------
# MAIN: Interactive comparison loop
# --------------------------------------------------

async def main():
    print()
    print("=" * 75)
    print("  INTERACTIVE COMPARISON: WITHOUT DSPy vs WITH DSPy")
    print("  (Manual prompt from this file vs DSPy from intent_dspy.py)")
    print("=" * 75)
    print()
    print("  Manual approach : litellm direct call + manual prompt")
    print("  DSPy approach   : imported from intent_dspy.py (already loaded)")
    print()
    print("  Commands:")
    print("    <query>    -> compare both approaches")
    print("    history    -> view conversation history")
    print("    clear      -> clear conversation history")
    print("    exit       -> quit and show summary")
    print()
    print("-" * 75)

    # State
    chat_history = ""
    all_results = []
    query_count = 0

    while True:
        print()
        query = input("You: ").strip()

        if query.lower() == "exit":
            break

        if query.lower() == "history":
            if chat_history.strip():
                print()
                print("--- Conversation History ---")
                print(chat_history)
                print("----------------------------")
            else:
                print("  (No history yet)")
            continue

        if query.lower() == "clear":
            chat_history = ""
            print("  History cleared.")
            continue

        if not query:
            print("  (Empty input, try again)")
            continue

        query_count += 1

        # -- Show input --
        print()
        print(f"--- QUERY #{query_count} ---")
        print(f"  Input        : {query}")
        print(f"  Chat History : {chat_history.strip() if chat_history.strip() else '(none)'}")
        print()

        # ========================================
        # APPROACH 1: WITHOUT DSPy (this file)
        # ========================================
        print("  [1] Running WITHOUT DSPy (manual prompt)...")
        try:
            manual = manual_detect_intent(query, chat_history)
            m_intent = manual["result"].intent
            m_chart = manual["result"].chart_type
            m_follow = manual["result"].is_follow_up
            m_ptok = manual["prompt_tokens"]
            m_ctok = manual["completion_tokens"]
            m_ttok = manual["total_tokens"]
            m_lat = manual["latency"]
        except Exception as e:
            print(f"  ERROR (manual): {e}")
            m_intent, m_chart, m_follow = "ERROR", None, False
            m_ptok = m_ctok = m_ttok = 0
            m_lat = 0.0

        # ========================================
        # APPROACH 2: WITH DSPy (from intent_dspy.py)
        # ========================================
        print()
        print("  [2] Running WITH DSPy (from intent_dspy.py)...")
        try:
            dspy_res = await dspy_detect_user_intent(query=query, chat_history=chat_history)
            d_intent = dspy_res["result"].intent
            d_chart = dspy_res["result"].chart_type
            d_follow = dspy_res["result"].is_follow_up
            d_token_info = dspy_res["token_info"]
            d_ptok = d_token_info.get("prompt_tokens", "N/A")
            d_ctok = d_token_info.get("completion_tokens", "N/A")
            d_ttok = d_token_info.get("total_tokens", "N/A")
            d_lat = dspy_res["latency_seconds"]
        except Exception as e:
            print(f"  ERROR (dspy): {e}")
            d_intent, d_chart, d_follow = "ERROR", None, False
            d_ptok = d_ctok = d_ttok = 0
            d_lat = 0.0

        # ========================================
        # SIDE-BY-SIDE COMPARISON
        # ========================================
        match = "YES" if m_intent == d_intent else "NO"

        print()
        print(f"  {'FIELD':<20} {'WITHOUT DSPy':<28} {'WITH DSPy':<28}")
        print(f"  {'-'*20} {'-'*28} {'-'*28}")
        print(f"  {'Intent':<20} {m_intent:<28} {d_intent:<28}")
        print(f"  {'Chart Type':<20} {str(m_chart):<28} {str(d_chart):<28}")
        print(f"  {'Follow-up':<20} {str(m_follow):<28} {str(d_follow):<28}")
        print(f"  {'-'*20} {'-'*28} {'-'*28}")
        print(f"  {'Prompt Tokens':<20} {str(m_ptok):<28} {str(d_ptok):<28}")
        print(f"  {'Completion Tokens':<20} {str(m_ctok):<28} {str(d_ctok):<28}")
        print(f"  {'Total Tokens':<20} {str(m_ttok):<28} {str(d_ttok):<28}")
        print(f"  {'-'*20} {'-'*28} {'-'*28}")
        print(f"  {'Latency':<20} {f'{m_lat:.3f}s ({m_lat*1000:.0f}ms)':<28} {f'{d_lat:.3f}s ({d_lat*1000:.0f}ms)':<28}")
        print(f"  {'-'*20} {'-'*28} {'-'*28}")
        print(f"  {'Both Match?':<20} {match}")

        # Token savings
        if isinstance(m_ttok, (int, float)) and isinstance(d_ttok, (int, float)) and m_ttok > 0:
            saved = m_ttok - d_ttok
            pct = (saved / m_ttok) * 100
            print(f"  {'Token Savings':<20} {saved} tokens ({pct:.1f}% {'saved' if pct > 0 else 'more'})")

        # Latency diff
        if m_lat > 0:
            lat_diff = m_lat - d_lat
            lat_pct = (lat_diff / m_lat) * 100
            faster = "DSPy faster" if lat_diff > 0 else "Manual faster"
            print(f"  {'Latency Diff':<20} {abs(lat_diff):.3f}s ({abs(lat_pct):.1f}% {faster})")

        print(f"  {'-'*76}")

        # Store result
        all_results.append({
            "query": query[:45],
            "manual_intent": m_intent,
            "dspy_intent": d_intent,
            "manual_tokens": m_ttok if isinstance(m_ttok, (int, float)) else 0,
            "dspy_tokens": d_ttok if isinstance(d_ttok, (int, float)) else 0,
            "manual_latency": m_lat,
            "dspy_latency": d_lat,
            "match": match,
        })

        # Update chat history
        chat_history += f"\nHuman: {query}"

    # ========================================
    # SUMMARY (on exit)
    # ========================================

    if not all_results:
        print("\nNo queries to summarize. Goodbye!")
        return

    n = len(all_results)
    total_m_tok = sum(r["manual_tokens"] for r in all_results)
    total_d_tok = sum(r["dspy_tokens"] for r in all_results)
    total_m_lat = sum(r["manual_latency"] for r in all_results)
    total_d_lat = sum(r["dspy_latency"] for r in all_results)
    match_count = sum(1 for r in all_results if r["match"] == "YES")

    print()
    print()
    print("=" * 95)
    print("  FINAL SUMMARY: ALL QUERIES")
    print("=" * 95)
    print()

    # Intent comparison table
    print(f"  {'#':<4} {'Query':<45} {'Manual Intent':<22} {'DSPy Intent':<22} {'Match':<6}")
    print(f"  {'-'*4} {'-'*45} {'-'*22} {'-'*22} {'-'*6}")
    for i, r in enumerate(all_results, 1):
        print(f"  {i:<4} {r['query']:<45} {r['manual_intent']:<22} {r['dspy_intent']:<22} {r['match']:<6}")

    # Token and latency table
    print()
    print(f"  {'#':<4} {'Query':<45} {'Manual Tok':<12} {'DSPy Tok':<12} {'Manual Lat':<12} {'DSPy Lat':<12}")
    print(f"  {'-'*4} {'-'*45} {'-'*12} {'-'*12} {'-'*12} {'-'*12}")
    for i, r in enumerate(all_results, 1):
        ml = f"{r['manual_latency']:.3f}s"
        dl = f"{r['dspy_latency']:.3f}s"
        print(f"  {i:<4} {r['query']:<45} {r['manual_tokens']:<12} {r['dspy_tokens']:<12} {ml:<12} {dl:<12}")

    # Totals
    print()
    print("-" * 95)
    print()
    print(f"  {'METRIC':<30} {'WITHOUT DSPy':<25} {'WITH DSPy':<25} {'DIFFERENCE':<20}")
    print(f"  {'-'*30} {'-'*25} {'-'*25} {'-'*20}")

    if total_m_tok > 0:
        tok_save = ((total_m_tok - total_d_tok) / total_m_tok) * 100
        tok_label = f"{tok_save:.1f}% {'saved' if tok_save > 0 else 'more'}"
    else:
        tok_save = 0
        tok_label = "N/A"
    print(f"  {'Total Tokens':<30} {total_m_tok:<25} {total_d_tok:<25} {tok_label}")
    print(f"  {'Avg Tokens/Query':<30} {total_m_tok/n:<25.0f} {total_d_tok/n:<25.0f}")

    if total_m_lat > 0:
        lat_save = ((total_m_lat - total_d_lat) / total_m_lat) * 100
        lat_label = f"{lat_save:.1f}% {'faster' if lat_save > 0 else 'slower'}"
    else:
        lat_save = 0
        lat_label = "N/A"
    print(f"  {'Total Latency':<30} {f'{total_m_lat:.2f}s':<25} {f'{total_d_lat:.2f}s':<25} {lat_label}")
    print(f"  {'Avg Latency/Query':<30} {f'{total_m_lat/n:.3f}s':<25} {f'{total_d_lat/n:.3f}s':<25}")
    print(f"  {'Both Gave Same Intent':<30} {f'{match_count}/{n} ({match_count/n*100:.0f}%)'}")

    # Verdict
    print()
    print("-" * 95)
    print("  VERDICT:")
    print("-" * 95)

    if total_m_tok > 0 and total_d_tok < total_m_tok:
        print(f"  TOKENS  : DSPy used {total_m_tok - total_d_tok} fewer tokens ({tok_save:.0f}% less)")
    elif total_m_tok > 0:
        print(f"  TOKENS  : Manual used {total_d_tok - total_m_tok} fewer tokens")
    else:
        print(f"  TOKENS  : Could not compare")

    if total_d_lat < total_m_lat:
        print(f"  LATENCY : DSPy was {total_m_lat - total_d_lat:.2f}s faster overall ({abs(lat_save):.0f}% faster)")
    else:
        print(f"  LATENCY : Manual was {total_d_lat - total_m_lat:.2f}s faster overall")

    print()
    print("=" * 95)
    print("  COMPARISON COMPLETE")
    print("=" * 95)
    print()
    print("Goodbye!")


if __name__ == "__main__":
    asyncio.run(main())
