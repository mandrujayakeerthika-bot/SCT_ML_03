import os
import shutil

source = "dogs-vs-cats (1)/train/train"

os.makedirs("dataset/cats", exist_ok=True)
os.makedirs("dataset/dogs", exist_ok=True)

cat_count = 0
dog_count = 0

for file in os.listdir(source):

    src = os.path.join(source, file)

    if file.startswith("cat") and cat_count < 100:
        shutil.copy(src, os.path.join("dataset/cats", file))
        cat_count += 1

    elif file.startswith("dog") and dog_count < 100:
        shutil.copy(src, os.path.join("dataset/dogs", file))
        dog_count += 1

    if cat_count == 100 and dog_count == 100:
        break

print(f"Cats copied: {cat_count}")
print(f"Dogs copied: {dog_count}")
print("Dataset prepared successfully!")