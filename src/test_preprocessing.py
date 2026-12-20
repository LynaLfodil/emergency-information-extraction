
from preprocessing import clean_tweet

# Test examples
tweets = [
    "RT @John: Help victims! #HurricaneMaria",
    "Donate here: https://example.com/donate",
    "People are missing after the earthquake &amp; need help!",
    "@FEMA Please provide food and water to families."
]

print("PREPROCESSING TEST RESULTS\n")

for tweet in tweets:
    print("ORIGINAL:")
    print(tweet)

    print("\nCLEANED:")
    print(clean_tweet(tweet))

    print("-" * 60)
