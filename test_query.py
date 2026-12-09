import requests
import json
import time

URL = "http://127.0.0.1:8000/api/v1/query"
payload = {
    "query": "What are the core components of a multi-agent RAG system?"
}

print(f"Sending request to {URL}...")
start_time = time.time()
try:
    response = requests.post(URL, json=payload, timeout=120)
    elapsed = time.time() - start_time
    print(f"Status Code: {response.status_code} (took {elapsed:.2f}s)\n")
    if response.status_code == 200:
        data = response.json()
        print("=== GENERATED RESPONSE ===")
        print(data.get("response"))
        print("\n=== EXECUTION LOGS ===")
        for log in data.get("execution_logs", []):
            print(f"- {log}")
    else:
        print("Error Response:", response.text)
except Exception as e:
    print(f"Failed to connect: {e}")
