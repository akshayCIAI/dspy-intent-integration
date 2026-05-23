# intent_dspy.py -- DSPy-based Intent Detection Module (Always Optimized)
#
# - Detector always loads the optimized version.
# - If no optimized file is found, auto-runs optimizer on first launch.
# - Uses dspy.Predict for fast, low-token classification.
# - Displays input, output, token count, and latency for each query.

import os
import sys
import time
import asyncio
import logging
from typing import Optional, Dict, Any

import dspy
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# --------------------------------------------------
# 1. OUTPUT SCHEMA
# --------------------------------------------------

VALID_INTENTS = {
    "data_query", "greeting", "gratitude", "out_of_scope",
    "data_definitions", "follow_up_viz_change", "follow_up_data_query",
}


class UnifiedIntent(BaseModel):
    """Structured output for intent classification."""
    intent: str = Field(description="Classified intent category")
    chart_type: Optional[str] = Field(default=None, description="Chart type if explicitly requested, else None")
    is_follow_up: bool = Field(default=False, description="Whether query builds on prior conversation context")


# --------------------------------------------------
# 2. DOMAIN CONTEXT
# --------------------------------------------------

DOMAIN_CONTEXT = """
Business vocabulary:

HCP = Healthcare Professional
HCO = Healthcare Organization
DCR = Data Change Request
SCHEMA_DRIFT = pipeline schema mismatch
golden record = mastered entity
SUSPICIOUS = AI verdict category
FAILED = failed pipeline verdict
VEEVA_PENDING_DCRs = pending Veeva requests
EMAIL_PENDING_REQUESTS = email queue
match score = entity resolution confidence
confidence score = AI confidence
pipeline = ingestion/data processing pipeline
merge recommendation = suggested entity merge
"""


# --------------------------------------------------
# 3. DSPy SIGNATURE registered
# --------------------------------------------------

class IntentClassification(dspy.Signature):
    """You are a master intent classifier for a data stewardship chatbot.
    Classify the user's query into exactly ONE intent by evaluating rules in priority order:

    INTENT CATEGORIES (evaluate top to bottom, first match wins):
    1. 'greeting'              -> Pure greetings (hi, hello, good morning).
    2. 'gratitude'             -> Pure thank-you messages.
    3. 'out_of_scope'          -> General knowledge, chit-chat, non-data questions.
       EXCEPTION: Domain keyword + causal language -> 'data_query'.
       EXCEPTION: Platform identity/capability questions -> 'data_definitions'.
    4. 'data_definitions'      -> "What is X?", "define X", platform identity,
                                  capability questions, conceptual explanations.
    5. 'follow_up_viz_change'  -> ONLY changes chart type for prior data.
    6. 'follow_up_data_query'  -> Follow-up needing new data, filters, or
                                  reasoning/causes about prior results.
    7. 'data_query'            -> DEFAULT: any data retrieval, calculation,
                                  comparison, analysis, or hybrid analytical query.

    CRITICAL RULES:
    - Mixed greeting + data question -> classify by data intent only.
    - "Why" / causal questions about prior data -> 'follow_up_data_query', NOT 'out_of_scope'.
    - Domain keywords (DCR, merge, pipeline, DQ, HCP, HCO, cluster, etc.)
      + external/causal language -> 'data_query', NEVER 'out_of_scope'.
    - out_of_scope classification ignores conversation history.
    """

    # Inputs
    query: str = dspy.InputField(desc="The user's current natural language query")
    chat_history: str = dspy.InputField(desc="Previous conversation turns providing context")
    metadata_context: str = dspy.InputField(desc="Database schema context: table names, columns, and descriptions")

    # Outputs
    intent: str = dspy.OutputField(
        desc="Exactly one of: data_query | greeting | gratitude | out_of_scope | data_definitions | follow_up_viz_change | follow_up_data_query"
    )
    chart_type: str = dspy.OutputField(
        desc="Explicit chart type if mentioned (bar, pie, line, etc.), otherwise 'None'"
    )
    is_follow_up: bool = dspy.OutputField(
        desc="True if query references or builds on previous conversation; False otherwise"
    )


# --------------------------------------------------
# 4. DSPy MODULE defined
# --------------------------------------------------

class IntentDetector(dspy.Module):
    """DSPy module for intent detection using direct Predict"""

    def __init__(self):
        super().__init__()
        self.classify = dspy.Predict(IntentClassification)

    def forward(self, query: str, chat_history: str, metadata_context: str) -> UnifiedIntent:
        result = self.classify(
            query=query,
            chat_history=chat_history,
            metadata_context=metadata_context,
        )

        # Normalize intent
        intent = result.intent.strip().lower().strip('"').strip("'")
        if intent not in VALID_INTENTS:
            logger.warning(f"Invalid intent '{intent}', defaulting to 'data_query'")
            intent = "data_query"

        # Normalize chart_type
        chart_type = result.chart_type
        if isinstance(chart_type, str):
            chart_type = chart_type.strip().lower().strip('"').strip("'")
            if chart_type in ("none", "null", "n/a", ""):
                chart_type = None

        # Normalize is_follow_up
        is_follow_up = result.is_follow_up
        if isinstance(is_follow_up, str):
            is_follow_up = is_follow_up.strip().lower() in ("true", "1", "yes")

        # Consistency checks
        if intent in ("follow_up_viz_change", "follow_up_data_query"):
            if not is_follow_up:
                logger.warning("Follow-up intent detected but is_follow_up=False. Forcing True.")
            is_follow_up = True

        if intent == "follow_up_viz_change" and chart_type is None:
            logger.warning("follow_up_viz_change detected but no chart_type specified.")

        return UnifiedIntent(intent=intent, chart_type=chart_type, is_follow_up=is_follow_up)


# --------------------------------------------------
# 5. TRAINING EXAMPLES
# --------------------------------------------------

def _ex(query, chat_history, intent, chart_type="None", is_follow_up=False):
    """Helper to build a dspy.Example with correct input keys."""
    return dspy.Example(
        query=query,
        chat_history=chat_history,
        metadata_context="<schema>",
        intent=intent,
        chart_type=chart_type,
        is_follow_up=is_follow_up,
    ).with_inputs("query", "chat_history", "metadata_context")


# Reduced trainset (10 examples, free-tier safe)
TRAINSET = [
    _ex("How many HCP merge recommendations are pending?", "", "data_query"),
    _ex("Give me a bar chart of pipeline runs by verdict.", "", "data_query", chart_type="bar"),
    _ex("What about FAILED ones?",
        "Human: Show me all SUSPICIOUS pipeline verdicts this week.",
        "follow_up_data_query", is_follow_up=True),
    _ex("Why does IntegriChain have so many violations?",
        "Human: Show DQ violations by table. AI: [data shown]",
        "follow_up_data_query", is_follow_up=True),
    _ex("Show that as a pie chart.",
        "Human: Show me pending HCP merge recommendations.",
        "follow_up_viz_change", chart_type="pie", is_follow_up=True),
    _ex("What is a golden record?", "", "data_definitions"),
    _ex("hi", "", "greeting"),
    _ex("thanks, that was helpful",
        "Human: Show DQ violations. AI: [data shown]", "gratitude"),
    _ex("What is the capital of France?", "", "out_of_scope"),
    _ex("how's your day going?", "", "out_of_scope"),
]

# Full trainset (use with paid API key)
TRAINSET_FULL = [
    _ex("How many HCP merge recommendations are currently in PENDING_REVIEW status?", "", "data_query"),
    _ex("Show me all Veeva CRM pipelines that had a SUSPICIOUS verdict this week.", "", "data_query"),
    _ex("Which DQ rules have the most violations in the last 30 days?", "", "data_query"),
    _ex("How many Veeva bundle DCRs are currently awaiting steward review?", "", "data_query"),
    _ex("Show me high-priority Veeva DCRs approaching SLA breach.", "", "data_query"),
    _ex("What needs my attention today?", "", "data_query"),
    _ex("Which source systems are the least healthy right now?", "", "data_query"),
    _ex("Give me a bar chart of pipeline runs by ai_verdict for this week.", "", "data_query", chart_type="bar"),
    _ex("Hey! How many merges are pending review today?", "", "data_query"),
    _ex("Veeva CRM pipeline returned SUSPICIOUS -- could a Veeva API update be responsible?", "", "data_query"),
    _ex("What about FAILED ones?",
        "Human: Show me all SUSPICIOUS pipeline verdicts this week.",
        "follow_up_data_query", is_follow_up=True),
    _ex("Why does IntegriChain have so many violations?",
        "Human: Show DQ violations by table. AI: [data shown]",
        "follow_up_data_query", is_follow_up=True),
    _ex("Now filter to just high-priority items.",
        "Human: Show me the email DCR queue depth.",
        "follow_up_data_query", is_follow_up=True),
    _ex("Thanks! Now filter to just Critical risk violations.",
        "Human: Show DQ violations by pipeline. AI: [data shown]",
        "follow_up_data_query", is_follow_up=True),
    _ex("Show that as a pie chart.",
        "Human: Show me pending HCP merge recommendations.",
        "follow_up_viz_change", chart_type="pie", is_follow_up=True),
    _ex("What is a golden record?", "", "data_definitions"),
    _ex("What does CREATE_NEW_ENTITY mean?", "", "data_definitions"),
    _ex("What is DataStewardshipAI?", "", "data_definitions"),
    _ex("How is this different from traditional stewardship?", "", "data_definitions"),
    _ex("hi", "", "greeting"),
    _ex("good morning", "", "greeting"),
    _ex("thanks, that was helpful",
        "Human: Show DQ violations. AI: [data shown]", "gratitude"),
    _ex("What is the stock price of Veeva Systems?", "", "out_of_scope"),
    _ex("What is the capital of France?", "", "out_of_scope"),
    _ex("how's your day going?", "", "out_of_scope"),
]


# --------------------------------------------------
# 6. METRIC FUNCTION registered (for optimizer evaluation)
# --------------------------------------------------

def intent_metric(example, prediction, trace=None) -> float:
    """
    Scoring:
      1.0 -> All three fields match (intent + chart_type + is_follow_up)
      0.7 -> Intent + is_follow_up match (chart_type mismatch)
      0.3 -> Only intent matches
      0.0 -> Intent mismatch
    """
    pred_intent = prediction.intent if hasattr(prediction, "intent") else ""
    pred_chart = str(getattr(prediction, "chart_type", "None"))
    pred_follow = getattr(prediction, "is_follow_up", False)

    intent_ok = pred_intent.strip().lower() == example.intent.strip().lower()
    chart_ok = pred_chart.strip().lower() == str(example.chart_type).strip().lower()
    follow_ok = bool(pred_follow) == bool(example.is_follow_up)

    if intent_ok and chart_ok and follow_ok:
        return 1.0
    elif intent_ok and follow_ok:
        return 0.7
    elif intent_ok:
        return 0.3
    return 0.0


# --------------------------------------------------
# 7. OPTIMIZER
# --------------------------------------------------

OPTIMIZED_MODEL_PATH = "optimized_intent_detector.json" #string stored


def optimize_intent_detector(trainset=None, save_path=OPTIMIZED_MODEL_PATH):
    """Run BootstrapFewShot optimization and save the artifact to disk."""
    from dspy.teleprompt import BootstrapFewShot#imports optimizer class from dspy

    trainset = trainset or TRAINSET #trainset usage

    print(f"\n{'=' * 50}")
    print("  AUTO-OPTIMIZING INTENT DETECTOR (first-time setup)")
    print(f"{'=' * 50}")
    print(f"  Training examples : {len(trainset)}")
    print(f"  Save path         : {save_path}")
    print(f"{'=' * 50}\n")

    optimizer = BootstrapFewShot(
        metric=intent_metric,
        max_bootstrapped_demos=2,
        max_labeled_demos=4,
        max_rounds=1,
    )

    det = IntentDetector()
    optimized = optimizer.compile(det, trainset=trainset) #passinf trainset
    optimized.save(save_path) #best demos saved to .json
    logger.info(f"Optimized IntentDetector saved to {save_path}")

    # Quick sanity check
    print("\n--- Sanity Test ---")
    result = optimized(
        query="How many merges are pending?",
        chat_history="",
        metadata_context=DOMAIN_CONTEXT,
    )
    print(f"  Query  : 'How many merges are pending?'")
    print(f"  Result : {result}")
    print("--- Optimization Complete ---\n")

    return optimized


# --------------------------------------------------
# 8. LM CONFIGURATION
# --------------------------------------------------

def configure_dspy_lm():#calling the function to configure the LM
    """Configure DSPy with Gemini (primary) or Azure OpenAI (fallback)."""
    try:
        lm = dspy.LM(
            "gemini/gemini-flash-latest",
            api_key=os.environ.get("GOOGLE_API_KEY"),
            temperature=0.0,
            max_tokens=1024,
        )
        dspy.configure(lm=lm)
        logger.info("DSPy configured with Gemini LM.")
    except Exception:
        logger.warning("Gemini unavailable, falling back to Azure OpenAI.")
        lm = dspy.LM(
            "azure/gpt-4o-mini",
            api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
            api_base=os.environ.get("AZURE_OPENAI_ENDPOINT"),
            api_version="2024-06-01",
            temperature=0.0,
            max_tokens=2048,
        )
        dspy.configure(lm=lm)


print("[TIMING] Starting LM configuration...")
lm_config_start = time.time()
configure_dspy_lm()
lm_config_time = time.time() - lm_config_start
print(f"[TIMING] LM configuration took: {lm_config_time:.4f} sec")
#configure the LM at the start nothing is returned, just setting up the LM for future calls

# --------------------------------------------------
# 9. LOAD DETECTOR (always optimized)
# --------------------------------------------------

def _load_detector() -> IntentDetector:
    """Load the optimized detector from disk, or auto-optimize if missing."""
    if os.path.exists(OPTIMIZED_MODEL_PATH):# .json exists --> load it, TRAINSET not used
        load_start = time.time()
        det = IntentDetector()
        det.load(OPTIMIZED_MODEL_PATH)
        load_time = time.time() - load_start
        logger.info(f"Loaded optimized detector from {OPTIMIZED_MODEL_PATH} in {load_time:.4f} sec")
        print(f"[TIMING] Detector loading took: {load_time:.4f} sec")
        return det

    logger.info(f"No optimized model at '{OPTIMIZED_MODEL_PATH}'. Running optimizer...")
    # .json MISSING --> run optimizer, TRAINSET used here
    return optimize_intent_detector(trainset=TRAINSET, save_path=OPTIMIZED_MODEL_PATH)


print("[TIMING] Loading detector...")
detector_load_start = time.time()
detector = _load_detector()#fucntion called now
detector_load_total = time.time() - detector_load_start
print(f"[TIMING] Total detector initialization: {detector_load_total:.4f} sec")


# --------------------------------------------------
# 10. TOKEN & LATENCY HELPERS
# --------------------------------------------------

def _extract_token_info() -> Dict[str, Any]:
    """Pull token usage from the last DSPy LM call history entry."""
    token_info = {
        "prompt_tokens": "N/A",
        "completion_tokens": "N/A",
        "total_tokens": "N/A",
    }

    try:
        lm = dspy.settings.lm
        if not hasattr(lm, "history") or not lm.history:
            return token_info

        last_entry = lm.history[-1]

        # Try response-level usage (OpenAI / litellm style)
        if "response" in last_entry:
            response = last_entry["response"]
            usage = getattr(response, "usage", None)
            if usage is None and isinstance(response, dict):
                usage = response.get("usage")

            if usage:
                if hasattr(usage, "prompt_tokens"):
                    token_info["prompt_tokens"] = usage.prompt_tokens
                    token_info["completion_tokens"] = usage.completion_tokens
                    token_info["total_tokens"] = usage.total_tokens
                elif isinstance(usage, dict):
                    token_info["prompt_tokens"] = usage.get("prompt_tokens", "N/A")
                    token_info["completion_tokens"] = usage.get("completion_tokens", "N/A")
                    token_info["total_tokens"] = usage.get("total_tokens", "N/A")

        # Fallback: some DSPy versions store usage at top level
        if token_info["total_tokens"] == "N/A" and "usage" in last_entry:
            usage = last_entry["usage"]
            if isinstance(usage, dict):
                token_info["prompt_tokens"] = usage.get("prompt_tokens", "N/A")
                token_info["completion_tokens"] = usage.get("completion_tokens", "N/A")
                token_info["total_tokens"] = usage.get("total_tokens", "N/A")

    except Exception as e:
        logger.debug(f"Could not extract token info: {e}")

    return token_info


def _get_last_prompt() -> str:
    """Extract the last prompt/messages sent to the LLM from DSPy history."""
    try:
        lm = dspy.settings.lm
        if not hasattr(lm, "history") or not lm.history:
            return "(Prompt details not available)"

        last_entry = lm.history[-1]

        if "messages" in last_entry:
            lines = []
            for msg in last_entry["messages"]:
                role = msg.get("role", "unknown").upper()
                content = msg.get("content", "")
                if len(content) > 500:
                    content = content[:500] + "... [truncated]"
                lines.append(f"  [{role}]: {content}")
            return "\n".join(lines)

        if "prompt" in last_entry:
            prompt = last_entry["prompt"]
            if len(prompt) > 500:
                prompt = prompt[:500] + "... [truncated]"
            return prompt

    except Exception as e:
        logger.debug(f"Could not extract last prompt: {e}")

    return "(Prompt details not available)"


# --------------------------------------------------
# 11. DETECT USER INTENT
# --------------------------------------------------

async def detect_user_intent(query: str, chat_history: str = "") -> Dict[str, Any]:
    """
    Detect user intent using the optimized DSPy detector.

    Returns a dict with:
      - result         : UnifiedIntent object
      - latency_seconds: time taken for the LLM call
      - token_info     : prompt, completion, and total token counts
      - prompt_sent    : actual prompt/messages sent to the LLM
      - timing_breakdown: detailed timing for each step
    """
    timing_breakdown = {}
    total_start = time.time()
    
    if not query or not query.strip():
        logger.warning("Received empty query.")
        return {
            "result": UnifiedIntent(intent="out_of_scope", chart_type=None, is_follow_up=False),
            "latency_seconds": 0.0,
            "token_info": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "prompt_sent": "(empty query -- no LLM call made)",
            "timing_breakdown": timing_breakdown,
        }

    try:
        # Time the actual LLM inference
        llm_start = time.time()
        result = detector(
            query=query,
            chat_history=chat_history or "",
            metadata_context=DOMAIN_CONTEXT,
        )
        llm_time = time.time() - llm_start
        timing_breakdown["llm_inference"] = llm_time

        # Time token extraction
        token_start = time.time()
        token_info = _extract_token_info()
        token_time = time.time() - token_start
        timing_breakdown["token_extraction"] = token_time

        # Time prompt extraction
        prompt_start = time.time()
        prompt_sent = _get_last_prompt()
        prompt_time = time.time() - prompt_start
        timing_breakdown["prompt_extraction"] = prompt_time

        timing_breakdown["total"] = time.time() - total_start

        logger.info(f"Intent detection result -> {result}")
        return {
            "result": result,
            "latency_seconds": llm_time,
            "token_info": token_info,
            "prompt_sent": prompt_sent,
            "timing_breakdown": timing_breakdown,
        }

    except Exception as e:
        logger.error(f"Error during intent detection: {e}", exc_info=True)
        timing_breakdown["total"] = time.time() - total_start
        return {
            "result": UnifiedIntent(intent="data_query", chart_type=None, is_follow_up=False),
            "latency_seconds": 0.0,
            "token_info": {"prompt_tokens": "N/A", "completion_tokens": "N/A", "total_tokens": "N/A"},
            "prompt_sent": f"(Error: {e})",
            "timing_breakdown": timing_breakdown,
        }


# --------------------------------------------------
# 12. MAIN -- Interactive Loop
# --------------------------------------------------

async def main():

    # Handle --reoptimize flag
    if "--reoptimize" in sys.argv:
        print("\nForce re-optimization requested...")

        if os.path.exists(OPTIMIZED_MODEL_PATH):
            os.remove(OPTIMIZED_MODEL_PATH)
            print(f"  Deleted old artifact: {OPTIMIZED_MODEL_PATH}")

        ts = TRAINSET_FULL if "--full" in sys.argv else TRAINSET
        label = "FULL (25 examples)" if "--full" in sys.argv else "REDUCED (10 examples)"
        print(f"  Using {label} trainset")

        global detector
        detector = optimize_intent_detector(trainset=ts)
        print("Re-optimization complete. Entering interactive mode...\n")

    # Interactive loop
    chat_history = ""

    print()
    print("=" * 55)
    print("  DSPy Intent Detection (Optimized, dspy.Predict)")
    print("  Showing: Input | Output | Token Count | Latency")
    print("=" * 55)
    print()
    print("  Model file:", OPTIMIZED_MODEL_PATH)
    print()
    print("  Commands:")
    print("    <query>    -> classify intent")
    print("    history    -> view conversation history")
    print("    clear      -> clear history")
    print("    exit       -> quit")
    print()
    print("  Flags (at launch):")
    print("    --reoptimize        -> re-run optimizer")
    print("    --reoptimize --full -> re-optimize with full trainset")
    print("-" * 55)

    while True:
        print()
        query = input("You: ").strip()

        if query.lower() == "exit":
            print("\nGoodbye!")
            break

        if query.lower() == "history":
            if chat_history.strip():
                print("\n--- Conversation History ---")
                print(chat_history)
                print("----------------------------")
            else:
                print("\n(No history yet)")
            continue

        if query.lower() == "clear":
            chat_history = ""
            print("\nHistory cleared.")
            continue

        if not query:
            print("(Empty input, try again)")
            continue

        # -- Show what's going into the LLM --
        print()
        print("--- INPUT ---")
        print(f"  Query          : {query}")
        print(f"  Chat History   : {chat_history.strip() if chat_history.strip() else '(none)'}")
        print(f"  Metadata       : {DOMAIN_CONTEXT[:80].strip()}...")
        print()

        # -- Call the detector --
        response = await detect_user_intent(query=query, chat_history=chat_history)

        intent_result = response["result"]
        latency = response["latency_seconds"]
        token_info = response["token_info"]
        prompt_sent = response["prompt_sent"]
        timing_breakdown = response.get("timing_breakdown", {})

        # -- Show the actual prompt sent --
        print("--- PROMPT SENT TO LLM ---")
        for line in prompt_sent.split("\n"):
            print(f"  {line}")
        print()

        # -- Show the output --
        print("--- OUTPUT ---")
        print(f"  Intent         : {intent_result.intent}")
        print(f"  Chart Type     : {intent_result.chart_type}")
        print(f"  Follow-up      : {intent_result.is_follow_up}")
        print()
        print("--- TOKENS ---")
        print(f"  Prompt Tokens  : {token_info['prompt_tokens']}")
        print(f"  Completion     : {token_info['completion_tokens']}")
        print(f"  Total          : {token_info['total_tokens']}")
        print()
        print("--- TIMING BREAKDOWN ---")
        if timing_breakdown:
            print(f"  LLM Inference      : {timing_breakdown.get('llm_inference', 0):.4f} sec ({timing_breakdown.get('llm_inference', 0) * 1000:.1f} ms)")
            print(f"  Token Extraction   : {timing_breakdown.get('token_extraction', 0):.6f} sec ({timing_breakdown.get('token_extraction', 0) * 1000:.2f} ms)")
            print(f"  Prompt Extraction  : {timing_breakdown.get('prompt_extraction', 0):.6f} sec ({timing_breakdown.get('prompt_extraction', 0) * 1000:.2f} ms)")
            print(f"  Total Time         : {timing_breakdown.get('total', 0):.4f} sec ({timing_breakdown.get('total', 0) * 1000:.1f} ms)")
        else:
            print(f"  Total Time         : {latency:.4f} sec ({latency * 1000:.1f} ms)")
        print("-" * 40)

        # Update history
        chat_history += f"\nHuman: {query}"


if __name__ == "__main__":
    asyncio.run(main())
