"""
============================================================
  Learnflu AI Chatbot - Test Suite
  File: tests/test_chatbot.py

  Run: python tests/test_chatbot.py
============================================================
"""

import os, sys, json, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocessor import preprocess
from trainer      import load_model, load_intents, build_dataset, train_model, evaluate_model


# ── Helper ─────────────────────────────────────────────────

def header(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


# ── Test 1: Preprocessor ──────────────────────────────────

def test_preprocessor():
    header("TEST 1 – NLP Preprocessor")
    cases = [
        ("Who is the Prime Minister of India?", "prime minister india"),
        ("What is AI?", "ai"),
        ("How can I BUILD a startup???", "build startup"),
    ]
    passed = 0
    for raw, expected_contains in cases:
        result = preprocess(raw)
        ok = all(w in result for w in expected_contains.split())
        status = "✓ PASS" if ok else "✗ FAIL"
        print(f"  {status}  '{raw}'")
        print(f"          → '{result}'")
        if ok:
            passed += 1
    print(f"\n  Result: {passed}/{len(cases)} passed")
    return passed == len(cases)


# ── Test 2: Dataset building ───────────────────────────────

def test_dataset():
    header("TEST 2 – Dataset Building")
    intents = load_intents()
    texts, labels, responses = build_dataset(intents)

    print(f"  Total samples    : {len(texts)}")
    print(f"  Unique intents   : {len(set(labels))}")
    print(f"  Responses loaded : {len(responses)}")

    ok = len(texts) > 0 and len(set(labels)) == 10 and len(responses) == 10
    print(f"\n  Result: {'✓ PASS' if ok else '✗ FAIL'}")
    return ok


# ── Test 3: Model training & accuracy ─────────────────────

def test_model_accuracy():
    header("TEST 3 – Model Training & Accuracy")
    intents = load_intents()
    texts, labels, responses = build_dataset(intents)
    pipeline, X_test, y_test = train_model(texts, labels)

    from sklearn.metrics import accuracy_score
    y_pred = pipeline.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"  Test Accuracy : {acc*100:.2f}%")

    ok = acc >= 0.70   # minimum acceptable threshold
    print(f"\n  Result: {'✓ PASS' if ok else '✗ FAIL'}  (threshold ≥ 70%)")
    return ok


# ── Test 4: Chatbot responses ─────────────────────────────

def test_chatbot_responses():
    header("TEST 4 – Chatbot Response Quality")
    try:
        pipeline, responses = load_model()
    except FileNotFoundError:
        print("  Model not found – training now …")
        intents = load_intents()
        texts, labels, responses = build_dataset(intents)
        pipeline, _, _ = train_model(texts, labels)
        from trainer import save_model
        save_model(pipeline, responses)

    test_cases = [
        ("Who is the Prime Minister of India?", "Narendra Modi"),
        ("What is AI?",                         "Artificial Intelligence"),
        ("How do I start a startup?",           "MVP"),
        ("What is Machine Learning?",           "Machine Learning"),
        ("Best programming language?",          "Python"),
    ]

    passed = 0
    for query, keyword in test_cases:
        processed = preprocess(query)
        intent    = pipeline.predict([processed])[0]
        response  = responses.get(intent, "")
        ok        = keyword.lower() in response.lower()
        status    = "✓ PASS" if ok else "✗ FAIL"
        print(f"  {status}  Q: '{query}'")
        print(f"          A: '{response[:80]}…'" if len(response) > 80 else f"          A: '{response}'")
        if ok:
            passed += 1

    print(f"\n  Result: {passed}/{len(test_cases)} passed")
    return passed == len(test_cases)


# ── Runner ─────────────────────────────────────────────────

if __name__ == '__main__':
    results = []

    results.append(test_preprocessor())
    results.append(test_dataset())
    results.append(test_model_accuracy())
    results.append(test_chatbot_responses())

    header("FINAL RESULTS")
    passed = sum(results)
    total  = len(results)
    print(f"\n  {passed}/{total} tests passed")

    if passed == total:
        print("\n  ✅  All tests passed! The chatbot is working correctly.")
    else:
        print("\n  ⚠️   Some tests failed. Check the output above for details.")
