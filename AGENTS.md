- Only for logging, printing use triple-quoted f-strings (`f"""..."""`) instead of regular strings (`"..."`) or single-line f-strings (`f"..."`)

- Loggings shoulf be in this format:
logger.info(f"""short info about what the action is about
→ details or specifics about df or paths or other
...
""")
