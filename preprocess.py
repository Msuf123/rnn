
from pathlib import Path

input_file = Path("book.txt")
output_file = Path("clean_book.txt")

messages = []

with input_file.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.rstrip("\n")

        # Expected columns:
        # timestamp, sender, recipient, message
        parts = line.split("\t", 3)

        if len(parts) != 4:
            continue

        timestamp, sender, recipient, message = parts

        message = message.strip()

        if not message:
            continue

        # Keep the actual conversation text
        messages.append(message)

clean_text = "\n".join(messages) + "\n"

output_file.write_text(clean_text, encoding="utf-8")

print("Preprocessing complete!")
print("Messages:", len(messages))
print("Characters:", len(clean_text))
print("Vocabulary:", len(set(clean_text)))
print("Output:", output_file)
