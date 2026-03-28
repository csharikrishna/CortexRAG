import httpx

def check_weaviate():
    url = "http://localhost:8081/v1/objects?class=DocumentChunk&limit=1"
    try:
        resp = httpx.get(url, timeout=5.0)
        data = resp.json()
        total = data.get('totalResults', 'Unknown')
        objects = data.get('objects', [])
        
        if objects:
            print(f"SUCCESS: Found {len(objects)} objects. First object: {objects[0].get('properties', {}).get('doc_name')}")
        else:
            print("EMPTY: No objects found in DocumentChunk collection.")
            
        print("Raw Response:", str(data)[:200])
    except Exception as e:
        print("ERROR connecting to Weaviate:", e)

if __name__ == "__main__":
    check_weaviate()
