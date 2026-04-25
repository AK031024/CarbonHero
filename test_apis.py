import app

def test_api():
    print("--- Testing Carbon Emissions ---")
    emissions = app.calculate_ai_emissions("driving my car for 10 kilometers")
    print(f"Result: {emissions} kg CO2")

    print("\n--- Testing News Fetch ---")
    news = app.fetch_environmental_news()
    if news:
        print(f"Successfully fetched {len(news)} news items.")
        for item in news:
            print(f"- {item.get('title', 'No Title')} ({item.get('source', 'No Source')})")
    else:
        print("News fetch failed.")

if __name__ == '__main__':
    # Initialize app context if needed, but not required since DB is not accessed in these functions.
    test_api()
