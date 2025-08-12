import pandas as pd
import json
def flatten_learning_outcomes(toc_json: dict) -> list:
    """
    Flattens the hierarchical TOC + LOs JSON into a list of dicts.
    Each dict represents one learning outcome with its context and text.
    """
    flat_rows = []

    for module_key, module_data in toc_json.items():
        module_title = module_data.get("Learning Module Title", "")

        for topic in module_data.get("Topics", []):
            topic_title = topic.get("Topic", "")
            start_page = topic.get("Start Page", "")
            end_page = topic.get("End Page", "")
            text = topic.get("text", "")
            learning_outcomes = topic.get("learning_outcomes", [])

            # No subtopics
            if not topic.get("Subtopics"):
                if learning_outcomes:
                    for lo in learning_outcomes:
                        flat_rows.append({
                            "Module": module_key,
                            "Module Title": module_title,
                            "Topic": topic_title,
                            "Subtopic": "",
                            "Start Page": start_page,
                            "End Page": end_page,
                            "Learning Outcome": lo,
                            "Text": text
                        })
                else:
                    flat_rows.append({
                        "Module": module_key,
                        "Module Title": module_title,
                        "Topic": topic_title,
                        "Subtopic": "",
                        "Start Page": start_page,
                        "End Page": end_page,
                        "Learning Outcome": "",
                        "Text": text
                    })

            # With subtopics
            else:
                for subtopic in topic["Subtopics"]:
                    if learning_outcomes:
                        for lo in learning_outcomes:
                            flat_rows.append({
                                "Module": module_key,
                                "Module Title": module_title,
                                "Topic": topic_title,
                                "Subtopic": subtopic,
                                "Start Page": start_page,
                                "End Page": end_page,
                                "Learning Outcome": lo,
                                "Text": text
                            })
                    else:
                        flat_rows.append({
                            "Module": module_key,
                            "Module Title": module_title,
                            "Topic": topic_title,
                            "Subtopic": subtopic,
                            "Start Page": start_page,
                            "End Page": end_page,
                            "Learning Outcome": "",
                            "Text": text
                        })

    return flat_rows


