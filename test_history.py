from utils.database import get_all_predictions

df = get_all_predictions()

print("Total applications:", len(df))

print("\nSaved applications:")
print(df)