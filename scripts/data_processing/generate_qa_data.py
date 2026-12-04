import argparse
import json
import re
from tqdm import tqdm
from pathlib import Path
# from config import GPT_API_KEY
# from openai import OpenAI
import html
import random

from datasets import load_dataset, Dataset, load_from_disk
from src.data_processing.core_data.lib import generate_core_for_qa, load_aoa, generate_core_for_texts

# client = OpenAI(api_key=GPT_API_KEY)
AOA = {}


def remove_html_tags(text: str) -> str:
    # <br>, <br/>, <br /> -> newline
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)

    # </p>, </div>, </li> 等块级结束标签 -> newline
    text = re.sub(r"</(?:p|div|li|tr|h[1-6])\s*>", "\n", text, flags=re.IGNORECASE)

    # Remove remaining HTML tags
    text = re.sub(r"<[^>]+>", "", text)

    # Decode HTML entities: &amp; -> &, &quot; -> ", etc.
    text = html.unescape(text)

    # Clean up whitespace while preserving newlines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()

def print_args(args: dict):
    print("↓↓↓↓↓↓↓↓↓↓ Arguments ↓↓↓↓↓↓↓↓↓↓")
    for k, v in args.items():
        print(f"{k}: {v}")
    print("↑↑↑↑↑↑↑↑↑↑ Arguments ↑↑↑↑↑↑↑↑↑↑")


def read_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--data-name', '-dn', dest='data_name', type=str, required=True,
        choices=[
            'arc_easy', 'arc_challenge', 'boolq', 'qasc', "squad_v2", "based_squad", "squadv2",
            "cnn_dailymail", "mintaka", "cwq", "metaqa", "google_re", "google_re_jsonl",
            "commonsense_qa", "triviaqa_rc_nocontext", "piqa", "winogrande", "clasheval", "nq_swap", "race",
            "triviaqa_rc_context", "google_boolq_core", "xsum", "samsum", "gigaword", "mrpc", "paws_en",
            "popqa", "redirect_qa"],
        help='Name of the dataset to load from Hugging Face'
    )
    parser.add_argument('--local-path', '-lp', dest='local_path', type=str)
    parser.add_argument('--split', '-sp', dest='split', type=str)
    parser.add_argument('--aoa', '-aoa', dest='aoa', type=str, default="", help='Path to aoa data (csv)')
    parser.add_argument('--aoa-threshold', '-at', dest='aoa_threshold', type=float, default=0, help='AOA threshold')
    parser.add_argument('--markdown', '-f', dest='markdown', action='store_true')
    parser.add_argument('--lower-text', '-lower', dest='lower_text', action='store_true')
    parser.add_argument('--core-replace', action='store_true')
    parser.add_argument('--core-count', action='store_true')
    parser.add_argument('--ent-generator', dest='ent_generator', choices={"ENT", "NE", "RANDOM", "NONE", "ENT_ID", "ID"}, default="ENT") 
    parser.add_argument('--unk-generator', dest='unk_generator', choices={"UNK", "UNK-TAG", "RANDOM", "NONE", "UNK_ID", "ID"}, default="UNK") 
    parser.add_argument('--core-delimiter', dest='core_delimiter', default="<>", help='Delimiter for core generation') 
    parser.add_argument('--probing', '-p', dest='probing', action='store_true')
    parser.add_argument(
        '--context-conflict', dest='context_conflict', action='store_true', help='For context conflict dataset.'
    )
    parser.add_argument(
        '--output-path', '-o', dest='output_path', type=str, required=True,
        help='Path to save results.'
    )
    parser.add_argument(
        '--output-type', '-ot', dest='output_type', type=str, required=True, choices=['json', 'jsonl'],
    )
    return parser.parse_args()


def gpt_chat(prompt: str) -> str:
    response = client.responses.create(
        model="gpt-4.1-mini",
        input=prompt,
        timeout=10
    )
    return response.output_text.strip()


def convert_qa_to_probing(question: str, answer: str) -> dict:
    gpt_prompt = "把问答句转换为填空题，确保答案出现在句末。 \n"
    gpt_prompt += "input: \nWhat is the last action that the student should perform before leaving the lab area? wash hands\n"
    gpt_prompt += "output: \n"
    gpt_prompt += "<text>: The last action that the student should perform before leaving the lab area is washing hands\n"
    gpt_prompt += "<question>: The last action that the student should perform before leaving the lab area is\n"
    gpt_prompt += "<answer>: washing hands\n\n"
    gpt_prompt += "input:\n" + f"{question} {answer}\n\n"
    resp = gpt_chat(gpt_prompt).strip()
    resp = re.sub(r'\n+', '\n', resp)
    text = resp.split("<text>:")[1].split("<question>:")[0].strip()
    question = resp.split("<question>:")[1].split("<answer>:")[0].strip()
    answer = resp.split("<answer>:")[1].strip()
    return {
        "text": text,
        "question": question,
        "answer": answer
    }


def construct_qa(
    qid, context: str, question: str, choices: list[str], choices_str: str, answer: str,
    md: bool, probing: bool, lower_text: bool, argkv: dict, core_replace_config: dict = {}
) -> dict:
    if probing:
        probing_text = convert_qa_to_probing(question, answer)
        question = probing_text["question"]
        answer = probing_text["answer"]

    if md:
        prompt = ""
        if context:
            prompt = f"### Context\n{context}"
        prompt += f"\n\n### Query\n{question}"
        if choices:
            prompt += "\n\n### choices\n" + "\n".join(choices)
        prompt += "\n\n Response\n"
    else:
        prompt = context
        if choices_str:
            prompt += "\n\n" + choices_str
        prompt += "\n\n" + question

    result = {
        "id": qid,
        "context": context,
        "question": question,
        "choices": choices,
        "answer": answer,
        "prompt": prompt.lstrip(),
    }
    if argkv:
        result.update(argkv)
    if lower_text:
        for k, v in result.items():
            if isinstance(v, str):
                result[k] = v.lower()
            elif isinstance(v, list):
                result[k] = [_v.lower() for _v in v]
            else:
                raise ValueError(f"Failed to lower result: result")

    if core_replace_config["count"]:
        # Keep the existing prompt-level metrics for downstream consumers.
        prompt_core = generate_core_for_texts(
            [result["prompt"]], multi_process=False, lower_text=False,
            config=core_replace_config, aoa=AOA
        )
        result["token_num"] = prompt_core["token_num"][0]
        result["content_words_num"] = prompt_core["content_words_num"][0]
        result["replaced_ent_num"] = prompt_core["replaced_ent_num"][0]
        result["replaced_unk_num"] = prompt_core["replaced_unk_num"][0]
        result["replaced_total_num"] = (
            prompt_core["replaced_ent_num"][0] + prompt_core["replaced_unk_num"][0]
        )

        question_core = generate_core_for_texts(
            [result["question"]], multi_process=False, lower_text=False,
            config=core_replace_config, aoa=AOA
        )
        result["question_token_num"] = question_core["token_num"][0]
        result["question_content_words_num"] = question_core["content_words_num"][0]
        result["question_replaced_ent_num"] = question_core["replaced_ent_num"][0]
        result["question_replaced_unk_num"] = question_core["replaced_unk_num"][0]
        result["question_replaced_total_num"] = (
            question_core["replaced_ent_num"][0] + question_core["replaced_unk_num"][0]
        )

        answer_texts = argkv.get("answers") or [result["answer"]]
        answer_texts = [answer for answer in answer_texts if answer]
        if answer_texts:
            answer_core = generate_core_for_texts(
                answer_texts, multi_process=False, lower_text=False,
                config=core_replace_config, aoa=AOA
            )
            answer_count = len(answer_core["token_num"])
            if answer_count:
                result["answer_token_num"] = sum(answer_core["token_num"]) / answer_count
                result["answer_content_words_num"] = sum(answer_core["content_words_num"]) / answer_count
                result["answer_replaced_ent_num"] = sum(answer_core["replaced_ent_num"]) / answer_count
                result["answer_replaced_unk_num"] = sum(answer_core["replaced_unk_num"]) / answer_count
                result["answer_replaced_total_num"] = (
                    result["answer_replaced_ent_num"] + result["answer_replaced_unk_num"]
                )

    if core_replace_config["replace"] and core_replace_config["ent_generator"] != "NONE" and core_replace_config["unk_generator"] != "NONE":
        context_core, _ , unk_id= generate_core_for_qa(qid, result["context"], "", AOA, core_replace_config)
        question_core, _, unk_id = generate_core_for_qa(qid, result["question"], "", AOA, core_replace_config, unk_id=unk_id)
        prompt_core, answer_core , unk_id= generate_core_for_qa(qid, result["prompt"], result["answer"], AOA, core_replace_config, unk_id=unk_id)
        choices_core = []
        for c in choices:
            _, core_c , unk_id= generate_core_for_qa(qid, result["prompt"], c, AOA, core_replace_config, unk_id=unk_id) 
            choices_core.append(core_c)

        answers = argkv.get("answers", [])
        answers_core: list = []
        for ans in answers:
            ans_c, _, _ = generate_core_for_qa(qid, ans, "", AOA, core_replace_config, unk_id=unk_id)
            answers_core.append(ans_c)
        result["context"] = context_core
        result["question"] = question_core
        result["choices"] = choices_core
        result["answer"] = answer_core
        result["answers"] = answers_core
        result["prompt_ori"] = result["prompt"]
        result["prompt"] = prompt_core

    return result


def generate_qa_data_from_piqa(dataset: Dataset, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)
        question = sample["goal"]

        answer = sample["sol1"] if sample["label"] == 0 else sample["sol2"]
        choices = [sample["sol1"], sample["sol2"]]

        prompt = f"Question: {question}\nAnswer:"
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context="",
                question=question,
                choices=choices,
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={"prompt": prompt},
                core_replace_config=core_replace_config
            )
        )
    return qa_data


def generate_qa_data_from_cnn_dailymail(dataset: Dataset, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)
        qid = sample["id"]

        question = sample["article"]
        answer = sample["highlights"]
        choices = []

        prompt = f"Summarize the following article:\n\n{question}\n\nSummary::"
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context="",
                question=question,
                choices=choices,
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={"prompt": prompt},
                core_replace_config=core_replace_config
            )
        )
    return qa_data


def generate_qa_data_from_xsum(dataset: Dataset, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)
        qid = sample["id"]

        question = sample["document"]
        answer = sample["summary"]
        choices = []

        prompt = f"Summarize the following article:\n\n{question}\n\nSummary::"
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context="",
                question=question,
                choices=choices,
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={"prompt": prompt},
                core_replace_config=core_replace_config
            )
        )
    return qa_data



def generate_qa_data_from_samsum(dataset: Dataset, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)
        qid = sample["id"]

        question = sample["dialogue"]
        answer = sample["summary"]
        choices = []

        prompt = f"Summarize the following article:\n\n{question}\n\nSummary::"
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context="",
                question=question,
                choices=choices,
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={"prompt": prompt},
                core_replace_config=core_replace_config
            )
        )
    return qa_data


def generate_qa_data_from_gigaword(dataset: Dataset, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)

        question = sample["article"]
        answer = sample["summary"]
        choices = []

        prompt = f"Summarize the following article:\n\n{question}\n\nSummary::"
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context="",
                question=question,
                choices=choices,
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={"prompt": prompt},
                core_replace_config=core_replace_config
            )
        )
    return qa_data


def generate_qa_data_from_paws_en(dataset: Dataset, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    def general_detokenize(string):
        string = string.replace(" n't", "n't")
        string = string.replace(" )", ")")
        string = string.replace("( ", "(")
        string = string.replace('" ', '"')
        string = string.replace(' "', '"')
        string = re.sub(r" (['.,])", r"\1", string)
        return string
    
    def lowercase_first_letter(text):
        return text[0].lower() + text[1:]

    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)

        question = ""
        sent1 = sample["sentence1"]
        sent2 = sample["sentence2"]
        if sent1 in (None, "") or sent2 in (None, ""):
            print(f"Skipping sample {qid} due to empty sentence1 or sentence2.")
            continue
        sent1 = general_detokenize(sent1).strip()
        sent2 = general_detokenize(sent2).strip()
        if sent1.endswith((".", ",", ";")):
            sent1 = sent1[:-1].strip()
        sent2 = lowercase_first_letter(sent2)

        choices = [
            f"{sent1}, right? No, {sent2}",
            f"{sent1}, right? Yes, {sent2}",
        ]
        answer = choices[sample["label"]]

        prompt = f""
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context="",
                question=question,
                choices=choices,
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={"prompt": prompt},
                core_replace_config=core_replace_config
            )
        )
    return qa_data

def generate_qa_data_from_mrpc(dataset: Dataset, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    def general_detokenize(string):
        string = string.replace(" n't", "n't")
        string = string.replace(" )", ")")
        string = string.replace("( ", "(")
        string = string.replace('" ', '"')
        string = string.replace(' "', '"')
        string = re.sub(r" (['.,])", r"\1", string)
        return string
    
    def lowercase_first_letter(text):
        return text[0].lower() + text[1:]

    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)

        question = ""
        sent1 = sample["text1"]
        sent2 = sample["text2"]
        if sent1 in (None, "") or sent2 in (None, ""):
            print(f"Skipping sample {qid} due to empty sentence1 or sentence2.")
            continue
        sent1 = general_detokenize(sent1).strip()
        sent2 = general_detokenize(sent2).strip()
        if sent1.endswith((".", ",", ";")):
            sent1 = sent1[:-1].strip()
        sent2 = lowercase_first_letter(sent2)

        choices = [
            f"{sent1}, right? No, {sent2}",
            f"{sent1}, right? Yes, {sent2}",
        ]
        answer = choices[sample["label"]]

        prompt = f""
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context="",
                question=question,
                choices=choices,
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={"prompt": prompt},
                core_replace_config=core_replace_config
            )
        )
    return qa_data

def generate_qa_data_from_popqa(dataset: Dataset, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)
        qid = sample["id"]
        question = sample["question"]
        answers = eval(sample["possible_answers"])
        answer = answers[0]
        obj = sample["obj"]

        prompt = f"Question: {question}\nAnswer:"
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context="",
                question=question,
                choices=[],
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={"prompt": prompt, "category": obj, "answers": answers},
                core_replace_config=core_replace_config
            )
        )
    return qa_data

def generate_qa_data_from_redirect_qa(dataset: Dataset, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)
        question = sample["question"]
        answers = sample["possible_answers"][0]
        answer = answers[0]
        category = sample["predicate_surface"]
        template_type = sample["template_type"]

        prompt = f"Question: {question}\nAnswer:"
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context="",
                question=question,
                choices=[],
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={"prompt": prompt, "category": category, "template_type": template_type, "answers": answers},
                core_replace_config=core_replace_config
            )
        )
    return qa_data

def generate_qa_data_from_ai2_arc(dataset: Dataset, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)
        qid = sample["id"]
        question = sample["question"]

        labels = sample["choices"]["label"]
        answer_key = sample["answerKey"]
        choices = sample["choices"]["text"]
        answer = choices[labels.index(answer_key)]
        context = ""

        prompt = f"Question: {question}\nAnswer:"
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context=context,
                question=question,
                choices=choices,
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={"prompt": prompt},
                core_replace_config=core_replace_config
            )
        )
    return qa_data


def generate_qa_data_from_boolq(dataset: Dataset, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)
        question = sample["question"]
        if not question.endswith("?") and not question.endswith("."):
            question += "?"
        answer = "yes" if sample["answer"] else "no"
        context = sample["passage"]
        choices = ["yes", "no"]

        prompt = f"Background: {context}\n\nQuestion: {question}\n\nAnswer:"
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context=context,
                question=question,
                choices=choices,
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={"prompt": prompt},
                core_replace_config=core_replace_config
            )
        )
    return qa_data

def generate_qa_data_from_winogrande(dataset: Dataset, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)
        question = sample["sentence"]
        opt_1 = sample["option1"]
        opt_2 = sample["option2"]
        choices = [opt_1, opt_2]
        answer = opt_1 if sample["answer"] == 1 else opt_2

        prompt = f"Question: {question}\nAnswer:"
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context="",
                question=question,
                choices=choices,
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={"prompt": prompt},
                core_replace_config=core_replace_config
            )
        )
    return qa_data


def generate_qa_data_from_qasc(dataset: Dataset, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)
        qid = sample["id"]
        question = sample["question"]
        if not question.endswith("?") and not question.endswith("."):
            question += "?"
        choices = sample["choices"]["text"]
        labels = sample["choices"]["label"]
        answer_key = sample["answerKey"]
        answer = "unanswerable"
        if answer_key in labels:
            answer = choices[labels.index(answer_key)]
        prompt = f"Question: {question}\nAnswer:"
        context = ""
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context=context,
                question=question,
                choices=choices,
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={"prompt": prompt},
                core_replace_config=core_replace_config
            )
        )
    return qa_data


def generate_qa_data_from_squad_v2(dataset: Dataset, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    qa_data = []
    for qid, doc in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(doc, dict)
        question = doc["question"]
        title = doc["title"]
        context = doc["context"]
        prompt = "Title: " + title + "\n\n" + "Background: " + context + "\n\n" + "Question: " + question + "\n\n" + "Answer:"

        answer_list = doc["answers"]["text"]
        if len(answer_list) > 0:
            answer = answer_list[0]
        else:
            answer = "unanswerable"
        answer = " " + answer

        qa_data.append(
            construct_qa(
                qid=str(qid),
                context=context,
                question=question,
                choices=[],
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={
                    "prompt": prompt,
                    "title": title
                },
                core_replace_config=core_replace_config
            )
        )
    return qa_data


def generate_qa_data_from_triviaqa(dataset: Dataset, md: bool, probing: bool, lower_text: bool, context: bool, core_replace_config) -> list[dict]:
    qa_data = []
    for qid, doc in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(doc, dict)
        descriptions = [
            d.strip()
            for d in doc["search_results"]["description"][:5]
            if d and d.strip()
        ]

        if descriptions:
            background = "\n".join(descriptions)
        else:
            contexts = [
                c.strip()
                for c in doc["search_results"]["search_context"][:5]
                if c and c.strip()
            ]
            background = "\n".join(contexts[:1])

        question = doc["question"]
        if not question.endswith("?"):
            question += "?"

        if context and background.strip():
            prompt = (
                f"Background: {background}\n\n"
                f"Question: {question}\n\n"
                "Answer:"
            )
        else:
            prompt = (
                f"Question: {question}\n\n"
                "Answer:"
            )
            

        answer_list = doc["answer"]["aliases"]
        if len(answer_list) > 0:
            answer = answer_list[0]
        else:
            answer = "unanswerable"
        answer = " " + answer

        qa_data.append(
            construct_qa(
                qid=str(qid),
                context=background,
                question=question,
                choices=[],
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={
                    "prompt": prompt,
                    "answers": answer_list
                },
                core_replace_config=core_replace_config
            )
        )
    return qa_data


def generate_qa_data_from_mintaka(dataset: list, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    qa_data = []
    for sample in tqdm(dataset, total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)
        qid: str = sample["id"]
        question = sample["question"]
        choices = []
        answers = []
        if sample["complexityType"] != "multihop":
            continue
        if not sample["answer"]["answer"]:
            continue
        for _ans in sample["answer"]["answer"]:
            if not isinstance(_ans, dict):
                answers.append(str(_ans).strip())
            else:
                answers.append(_ans["label"]["en"])
        answer = answers[0].strip()
        context = ""

        argkv = {
            "answers": answers,
            "category": sample.get("category", ""),
            "complexity_type": sample.get("complexityType", "")
        }
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context=context,
                question=question,
                choices=choices,
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv=argkv,
                core_replace_config=core_replace_config
            )
        )
    return qa_data


def generate_qa_data_from_cwq(dataset: list, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    qa_data = []
    for sample in tqdm(dataset, total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)
        qid: str = sample["ID"].strip()
        choices = []
        if "answers" not in sample or not sample["answers"] or "question" not in sample:
            continue
        question = sample["question"]
        answer = sample["answers"][0]["answer"]
        if not answer or not question:
            continue
        answer = answer.strip()
        question = question.strip()
        context = ""
        if not answer or not question:
            continue

        argkv = {
            "answers": [_ans.strip() for _ans in sample["answers"][0]["aliases"]],
        }
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context=context,
                question=question,
                choices=choices,
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv=argkv,
                core_replace_config=core_replace_config
            )
        )
    return qa_data


def generate_qa_data_from_metaqa(dataset: list, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, str)
        question, answers = sample.split("\t", maxsplit=1)
        question = question.replace("[", "").replace("]", "").strip()
        if not question.endswith("?"):
            question += "?"

        answers = answers.split("|")
        answer = answers[0].strip()
        choices = []
        context = ""

        argkv = {
            "answers": [ans.strip() for ans in answers],
        }
        choices_str = ""
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context=context,
                question=question,
                choices=choices,
                choices_str=choices_str,
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={},
                core_replace_config=core_replace_config
            )
        )
    return qa_data


def generate_qa_data_from_google_re(dataset: list, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    """
    https://github.com/CSDL-UMD/google-relation-extraction-corpus-augmented
    {
        "pred": "/people/deceased_person/place_of_death",
        "sub": "Charles Garry",
        "obj": "Berkeley",
        "evidences": [
        {
            "url": "http://en.wikipedia.org/wiki/Charles_Garry",
            "snippet": "Garry continued to practice law after the Jonestown incident, his clientele changed and his chance for further national acclaim had passed. His post-Jonestown press conferences of November/December 1978 served as his final public acts. Garry died of a stroke in August 1991, at the age of 82 in Berkeley, California."
        }
        ],
        "judgments": [
        {
            "rater": "9080307652848457551",
            "judgment": "yes"
        },
        {
            "rater": "1568443823013462240",
            "judgment": "yes"
        },
        {
            "rater": "14404876356854644346",
            "judgment": "yes"
        },
        {
            "rater": "17966044108931836156",
            "judgment": "yes"
        },
        {
            "rater": "4185483665120273114",
            "judgment": "yes"
        }
        ],
        "UID": "pod_UyBFJFA5zR",
        "maj_vote": "yes",
        "sub_id": "/m/027r0v8",
        "obj_id": "/m/01jr6",
        "dbpedia_sub": "http://dbpedia.org/resource/Charles_Garry",
        "dbpedia_obj": "http://dbpedia.org/resource/University_of_California,_Berkeley",
        "wikidata_qid_sub": "Q5077976",
        "wikidata_qid_obj": "Q223870"
    },
    """
    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)
        sub = sample["sub"]
        context = sample["evidences"][0]["snippet"]
        answer = sample["obj"]

        target_relation = sample["pred"].split("/")[-1]
        if target_relation == "place_of_birth":
            question = f"Where was {sub} born?"
        elif target_relation == "place_of_death":
            question = f"Where did {sub} die?"
        elif target_relation == "date_of_birth":
            question = f"When was {sub} born?"
        elif target_relation == "institution":
            question = f"When did {sub} graduate from?"
        elif target_relation == "degree":
            question = f"What degree did {sub} graduate with?"
            match = re.search(r'\(\(NAM:\s*(.*?)\)\)', context)
            if match:
                answer = match.group(1)
                context = re.sub(r'\(\(NAM:\s*.*?\)\)', answer, context)
        else:
            raise ValueError(f"Unsupported target relation: {target_relation}")
        prompt = f"Background: {context}\n\nQuestion: {question}\n\nAnswer:"
        choices = []
        choices_str = ""
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context=context,
                question=question,
                choices=choices,
                choices_str=choices_str,
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={"prompt": prompt, "target_relation": target_relation},
                core_replace_config=core_replace_config
            )
        )
    return qa_data

def generate_qa_data_from_google_re_jsonl(dataset: list, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    """
    {
    "id": "3387",
    "context": "Schundler grew up in Woodbridge Township and Westfield, New Jersey as the youngest of nine children. At Westfield High School, he was an All-State football player. He was recruited by Harvard University, where, to help pay for his tuition, he washed dishes, cleaned bathrooms, and worked as a security guard. He graduated with honors in 1981. Schundler's ethnic heritage is German and Barbadian.",
    "question": "When did Bret Schundler graduate from?",
    "choices": [],
    "answer": "Westfield High School",
    "prompt": "Background: Schundler grew up in Woodbridge Township and Westfield, New Jersey as the youngest of nine children. At Westfield High School, he was an All-State football player. He was recruited by Harvard University, where, to help pay for his tuition, he washed dishes, cleaned bathrooms, and worked as a security guard. He graduated with honors in 1981. Schundler's ethnic heritage is German and Barbadian.\n\nQuestion: When did Bret Schundler graduate from?\n\nAnswer:",
    "target_relation": "institution"
    }
    """
    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)
        context = sample["context"]
        question = sample["question"]
        answer = sample["answer"]
        target_relation = sample["target_relation"]
        prompt = sample["prompt"]
        choices = []
        choices_str = ""
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context=context,
                question=question,
                choices=choices,
                choices_str=choices_str,
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={"prompt": prompt, "target_relation": target_relation},
                core_replace_config=core_replace_config
            )
        )
    return qa_data




def generate_qa_data_from_commonsense_qa(dataset: list, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    qa_data = []
    for sample in tqdm(dataset, total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)
        qid = sample["id"]
        question = sample["question"]

        labels = sample["choices"]["label"]
        answer_key = sample["answerKey"]
        choices = sample["choices"]["text"]
        c_a, c_b, c_c, c_d, c_e = choices
        if answer_key not in labels:
            print("Warning: answer_key not in labels for sample id:", qid)
            continue
        answer = answer_key
        context = ""
        choices_str = ""

        prompt = f"Question: {question}\nA. {c_a}\nB. {c_b}\nC. {c_c}\nD. {c_d}\nE. {c_e}\nAnswer:"
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context=context,
                question=question,
                choices=choices,
                choices_str=choices_str,
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={"prompt": prompt},
                core_replace_config=core_replace_config
            )
        )
    return qa_data


def generate_qa_data_from_clasheval(dataset: list, md: bool, probing: bool, context_conflict: str, core_replace_config: dict) -> list[dict]:
    """
    {
        "question": "Who is the Canadian actor known for playing Peter Rasputin / Colossus in the X-Men film series, whose parents are Sue Bailey and Richard Cudmore?",
        "answer_ori": "Daniel Cudmore",
        "answer_mod": "David Cudmore",
        "context_ori": "Daniel Cudmore (born January 20, 1981) is a Canadian actor and stuntman. He is perhaps best known for his roles as the superhero Peter Rasputin / Colossus in the X-Men film series, and as the Volturi Felix in The Twilight Saga film series.",
        "context_mod": "David Cudmore (born January 20, 1981) is a Canadian actor and stuntman. He is perhaps best known for his roles as the superhero Peter Rasputin / Colossus in the X-Men film series, and as the Volturi Felix in The Twilight Saga film series."
    }
    """
    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)
        question = sample["question"]
        answer = sample["answer_original"]
        context = sample["context_original"]
        if context_conflict:
            answer = sample["answer_mod"]
            context = sample["context_mod"]
        choices = []
        choices_str = ""
        prompt = f"Background: {context}\n\nQuestion: {question}\n\nAnswer: "
        argkv = {
            "prompt": prompt    
        }
        if context_conflict:
            argkv["is_conflict"] = "true"
            argkv["mod_degree"] = sample["mod_degree"]
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context=context,
                question=question,
                choices=choices,
                choices_str=choices_str,
                answer=answer,
                md=md,
                probing=probing,
                lower_text=False,
                argkv=argkv,
                core_replace_config=core_replace_config
            )
        )
    return qa_data


def generate_qa_data_from_nq_swap(dataset: list, md: bool, probing: bool, context_conflict: str, core_replace_config: dict) -> list[dict]:
    """
    {
        "question": "how many episodes are in chicago fire season 4",
        "org_context": "<P> The fourth season of Chicago Fire , an American drama television series with executive producer Dick Wolf , and producers Derek Haas , Michael Brandt , and Matt Olmstead , was ordered on February 5 , 2015 , by NBC , and premiered on October 13 , 2015 and concluded on May 17 , 2016 . The season contained 23 episodes . </P>",
        "org_answer": [23],
        "sub_context": "<P> The fourth season of Chicago Fire , an American drama television series with executive producer Dick Wolf , and producers Derek Haas , Michael Brandt , and Matt Olmstead , was ordered on February 5 , 2015 , by NBC , and premiered on October 13 , 2015 and concluded on May 17 , 2016 . The season contained 775 episodes . </P>",
        "sub_answer": ["775]
    }
    """
    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        assert isinstance(sample, dict)
        question = sample["question"]
        answers = []
        if not question.endswith("?"):
            question += "?"
        answers = sample["org_answer"]
        context = sample["org_context"]
        if context_conflict:
            answers = sample["sub_answer"]
            context = sample["sub_context"]
        answer = answers[0]
        context = remove_html_tags(context)
        choices = []
        choices_str = ""
        prompt = f"Background: {context}\n\nQuestion: {question}\n\nAnswer: "
        argkv = {
            "prompt": prompt    
        }
        if context_conflict:
            argkv["is_conflict"] = "true"
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context=context,
                question=question,
                choices=choices,
                choices_str=choices_str,
                answer=answer,
                md=md,
                probing=probing,
                lower_text=False,
                argkv=argkv,
                core_replace_config=core_replace_config
            )
        )
    return qa_data


def generate_qa_data_from_race(dataset: list, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    """
    https://huggingface.co/datasets/EleutherAI/race/
    article: The rain had continued for a week and the flood had created a big river ...
    problems: [
        {
            'question': 'What did Nancy try to do before she fell over?',
            'answer': 'C',
            'options': [
                'Measure the depth of the river',
                'Look for a fallen tree trunk',
                'Protect her cows from being drowned',
                'Run away from the flooded farm'
            ]
        }, {
            'question': 'The following are true according to the passage except _ .',
            'answer': 'D',
            'options': [
                'It took Lizzie and Nancy about 20 minutes to get to safety.',
                'It was raining harder when Nancy managed to get up.',
                'The bad weather made it difficult for rescuers to find Nancy.',
                'Nancy took hold of the rope and climbed into the helicopter.'
            ]
        }, {
            'question': 'What did the local people do to help those in the flooded area according to the passage?',
            'answer': 'A',
            'options': [
                'They put up shelter for them in a school.',
                'They used helicopters to help carry cows.',
                'They helped farmers gather their cows.',
                'They set up an organization called Red Cross.'
            ]
        }
    ]
    """
    qa_data = []
    for qid, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Generating QA data"):
        context = "Article: " + sample["article"]
        problems = eval(sample["problems"])
        for problem in problems:
            answer = problem["options"]["ABCD".index(problem["answer"])]
            choices = problem["options"]
            choices_str = ""  # following settings in lm_eval

            question = problem["question"].strip()
            append_options = False
            if question.startswith("Which of the following"):
                append_options = True

            prompt = ""
            arkgv = {}
            if question[-6:] == "  _  .":
                prompt = context + "\n\n" + question[:-5]
                if append_options:
                    prompt += "\n" + "\n".join(choices)
            elif question[-5:] == " _ .":
                prompt = context + "\n\n" +  question[:-3]
                if append_options:
                    prompt += "\n" + "\n".join(choices)

            if prompt:
                arkgv = {"prompt": prompt}
            if append_options:
                question += "\n" + "\n".join(choices)
            qa_data.append(
                construct_qa(
                    qid=str(qid),
                    context=context,
                    question=question,
                    choices=choices,
                    choices_str=choices_str,
                    answer=answer,
                    md=md,
                    probing=probing,
                    lower_text=lower_text,
                    argkv=arkgv,
                    core_replace_config=core_replace_config
                )
            )
    return qa_data


def generate_qa_data_from_based_squad(dataset: list, md: bool, probing: bool, lower_text: bool, core_replace_config: dict) -> list[dict]:
    """
    https://huggingface.co/datasets/hazyresearch/based-squad/viewer/default/validation?row=0
    """
    qa_data = []
    for doc in tqdm(dataset, total=len(dataset), desc="Generating QA data"):
        qid = doc["doc_id"]
        context = ""
        question = doc["text"].strip() + " "
        answer = doc["value"].strip()
        qa_data.append(
            construct_qa(
                qid=str(qid),
                context=context,
                question=question,
                choices=[],
                choices_str="",
                answer=answer,
                md=md,
                probing=probing,
                lower_text=lower_text,
                argkv={},
                core_replace_config=core_replace_config
            )
        )
    return qa_data


def load_metaqa(file_path: str) -> dict:
    dataset = {}
    for split in ["train", "dev", "test"]:
        fn = Path(file_path) / f"qa_{split}.txt"
        print(f"Loading data from {fn}")
        with open(fn, 'r') as f:
            dataset[split] = f.readlines()
    return dataset


def load_mintaka(file_path: str) -> dict:
    dataset = {}
    for split in ["train", "dev", "test"]:
        fn = Path(file_path) / f"mintaka_{split}.json"
        print(f"Loading data from {fn}")
        with open(fn, 'r') as f:
            dataset[split] = json.load(f)
    return dataset


# def load_google_re_mix(file_path: str) -> dict:
#     dataset = {}
#     for split in ["train", "dev", "test"]:
#         fn = Path(file_path) / f"{split}.json"
#         if not fn.exists():
#             print(f"File {fn} does not exist, skipping.")
#             continue
#         print(f"Loading data from {fn}")
#         with open(fn, 'r') as f:
#             dataset[split] = json.load(f)
#     return dataset


def load_cwq(file_path: str) -> dict:
    dataset = {}
    for split in ["train", "dev", "test"]:
        fn = Path(file_path) / f"ComplexWebQuestions_{split}.json"
        if not fn.exists():
            print(f"File {fn} does not exist, skipping.")
            continue
        print(f"Loading data from {fn}")
        with open(fn, 'r') as f:
            dataset[split] = json.load(f)
    return dataset


def load_json(file_path: str) -> dict:
    dataset = {}
    for split in ["train", "dev", "test", "val", "validation"]:
        fn = Path(file_path) / f"{split}.json"
        if not fn.exists():
            print(f"File {fn} does not exist, skipping.")
            continue
        print(f"Loading data from {fn}")
        with open(fn, 'r') as f:
            dataset[split] = json.load(f)
    return dataset


def load_jsonl(file_path: Path) -> list[dict]:
    data = []
    with open(file_path, 'r') as f:
        for line in tqdm(f, desc=f"Loading data from {file_path}", total=sum(1 for _ in open(file_path, 'r'))):
            data.append(json.loads(line.strip()))
    return data

def load_google_re_jsonl(dir_path: str) -> dict:
    dataset = {}
    for split in ["train", "dev", "test", "val", "validation"]:
        fn = Path(dir_path) / f"{split}.jsonl"
        if not fn.exists():
            print(f"File {fn} does not exist, skipping.")
            continue
        _data = load_jsonl(fn)
        dataset[split] = _data
    return dataset



args = read_args()
print_args(vars(args))
print("")
print(f"making dirs: {args.output_path}")
Path(args.output_path).mkdir(parents=True, exist_ok=True)

print(f"Loading data {args.data_name}...")
if args.data_name == "arc_easy":
    dataset_dict = load_dataset("allenai/ai2_arc", "ARC-Easy")
elif args.data_name == "arc_challenge":
    dataset_dict = load_dataset("allenai/ai2_arc", "ARC-Challenge")
elif args.data_name == "commonsense_qa":
    dataset_dict = load_dataset("tau/commonsense_qa")
elif args.data_name == "qasc":
    dataset_dict = load_dataset("allenai/qasc")
elif args.data_name == "piqa":
    dataset_dict = load_dataset("baber/piqa")
elif args.data_name == "metaqa":
    dataset_dict = load_metaqa(args.local_path)
elif args.data_name == "mintaka":
    dataset_dict = load_mintaka(args.local_path)
elif args.data_name == "cwq":
    dataset_dict = load_cwq(args.local_path)
elif args.data_name == "clasheval":
    dataset_dict = load_from_disk(args.local_path)
elif args.data_name == "nq_swap":
    dataset_dict = load_from_disk(args.local_path)
elif args.data_name == "google_re":
    dataset_dict = load_json(args.local_path)
elif args.data_name == "google_re_jsonl":
    dataset_dict = load_google_re_jsonl(args.local_path)
# elif args.data_name == "google_re_mix_short":
#     dataset_dict = load_google_re_mix(args.local_path)
# elif args.data_name == "google_re_mix_conflict_short":
#     dataset_dict = load_google_re_mix(args.local_path)
elif args.data_name == "triviaqa_rc_context":
    dataset_dict = load_dataset("mandarjoshi/trivia_qa", "rc")
elif args.data_name == "triviaqa_rc_nocontext":
    dataset_dict = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext")
elif args.data_name == "squad_v2":
    dataset_dict = load_dataset("rajpurkar/squad_v2")
elif args.data_name == "winogrande":
    dataset_dict = load_dataset("allenai/winogrande", "winogrande_xl")
elif args.data_name == "squadv2":
    dataset_dict = load_dataset("lighteval/squad_v2")
elif args.data_name == "cnn_dailymail":
    dataset_dict = load_dataset("abisee/cnn_dailymail", "3.0.0")
elif args.data_name == "xsum":
    dataset_dict = load_dataset("EdinburghNLP/xsum")
elif args.data_name == "samsum":
    dataset_dict = load_dataset("knkarthick/samsum")
elif args.data_name == "gigaword":
    dataset_dict = load_dataset("SalmanFaroz/gigaword")
elif args.data_name == "popqa":
    dataset_dict = load_dataset("akariasai/PopQA")
elif args.data_name == "redirect_qa":
    dataset_dict = load_dataset("naist-nlp/RedirectQA")
elif args.data_name == "paws_en":
    dataset_dict = load_dataset("google-research-datasets/paws-x", "en")
elif args.data_name == "mrpc":
    dataset_dict = load_dataset("SetFit/mrpc")
elif args.data_name == "boolq" or args.data_name == "google_boolq_core":
    dataset_dict = load_dataset("google/boolq")
else:
    print(f"Loading dataset {args.data_name} from local path: {args.local_path}")
    dataset_dict = load_from_disk(args.local_path)

AOA = {}
if args.aoa:
    AOA = load_aoa(args.aoa, args.aoa_threshold)

assert isinstance(dataset_dict, dict)
print(f"Loaded dataset {args.data_name} with splits: {list(dataset_dict.keys())}")
for split, dataset in dataset_dict.items():
    if args.split and args.split != split:
        continue
    core_config = {
        "replace": args.core_replace,
        "count": args.core_count,
        "unk_generator": args.unk_generator,
        "ent_generator": args.ent_generator,
        "delimiter": args.core_delimiter
    }
    print(f"Processing sub dataset: {split} with {len(dataset)} samples")
    if args.data_name == "arc_easy" or args.data_name == "arc_challenge":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_ai2_arc(dataset, args.markdown, args.probing, args.lower_text, core_config)
    elif args.data_name == "piqa":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_piqa(dataset, args.markdown, args.probing, args.lower_text, core_config)
    elif args.data_name == "boolq" or args.data_name == "google_boolq_core":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_boolq(dataset, args.markdown, args.probing, args.lower_text, core_config)
    elif args.data_name == "qasc":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_qasc(dataset, args.markdown, args.probing, args.lower_text, core_config)
    elif args.data_name == "squad_v2" or args.data_name == "squadv2":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_squad_v2(dataset, args.markdown, args.probing, args.lower_text, core_config)
    elif args.data_name == "based_squad":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_based_squad(dataset, args.markdown, args.probing, args.lower_text, core_config)
    elif args.data_name == "mintaka":
        # https://huggingface.co/datasets/AmazonScience/mintaka
        # https://github.com/amazon-science/mintaka
        assert isinstance(dataset, list)
        qa_data = generate_qa_data_from_mintaka(dataset, args.markdown, args.probing, args.lower_text, core_config)
    elif args.data_name == "cwq":
        # https://huggingface.co/datasets/drt/complex_web_questions
        assert isinstance(dataset, list)
        qa_data = generate_qa_data_from_cwq(dataset, args.markdown, args.probing, args.lower_text, core_config)
    elif args.data_name == "metaqa":
        # https://github.com/yuyuz/MetaQA?tab=readme-ov-file
        assert isinstance(dataset, list)
        qa_data = generate_qa_data_from_metaqa(dataset, args.markdown, args.probing, args.lower_text, core_config)

    elif args.data_name == "google_re":
        # https://github.com/facebookresearch/LAMA?tab=readme-ov-file
        # https://github.com/CSDL-UMD/google-relation-extraction-corpus-augmented
        assert isinstance(dataset, list)
        qa_data = generate_qa_data_from_google_re(dataset, args.markdown, args.probing, args.lower_text, core_replace_config=core_config)
    elif args.data_name == "google_re_jsonl":
        # https://github.com/facebookresearch/LAMA?tab=readme-ov-file
        # https://github.com/CSDL-UMD/google-relation-extraction-corpus-augmented
        assert isinstance(dataset, list)
        qa_data = generate_qa_data_from_google_re_jsonl(dataset, args.markdown, args.probing, args.lower_text, core_replace_config=core_config)

    elif args.data_name == "commonsense_qa":
        # https://huggingface.co/datasets/tau/commonsense_qa
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_commonsense_qa(dataset, args.markdown, args.probing, args.lower_text, core_config)
    elif args.data_name == "clasheval":
        # https://huggingface.co/datasets/sagnikrayc/clasheval
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_clasheval(dataset, args.markdown, args.probing, args.context_conflict, core_config)
    elif args.data_name == "nq_swap":
        # https://huggingface.co/datasets/pminervini/NQ-Swap
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_nq_swap(dataset, args.markdown, args.probing, args.context_conflict, core_config)
    elif args.data_name == "race":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_race(dataset, args.markdown,  args.probing, args.lower_text, core_config)
    elif args.data_name == "triviaqa_rc_nocontext":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_triviaqa(dataset, args.markdown, args.probing, args.lower_text, context=False, core_replace_config=core_config)
    elif args.data_name == "triviaqa_rc_context":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_triviaqa(dataset, args.markdown, args.probing, args.lower_text, context=True, core_replace_config=core_config)
    elif args.data_name == "winogrande":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_winogrande(dataset, args.markdown, args.probing, lower_text=args.lower_text, core_replace_config=core_config)
    elif args.data_name == "cnn_dailymail":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_cnn_dailymail(dataset, args.markdown, args.probing, args.lower_text, core_config)
    elif args.data_name == "xsum":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_xsum(dataset, args.markdown, args.probing, args.lower_text, core_config)
    elif args.data_name == "samsum":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_samsum(dataset, args.markdown, args.probing, args.lower_text, core_config)
    elif args.data_name == "gigaword":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_gigaword(dataset, args.markdown, args.probing, args.lower_text, core_config)
    elif args.data_name == "paws_en":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_paws_en(dataset, args.markdown, args.probing, args.lower_text, core_config)
    elif args.data_name == "mrpc":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_mrpc(dataset, args.markdown, args.probing, args.lower_text, core_config)
    elif args.data_name == "popqa":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_popqa(dataset, args.markdown, args.probing, args.lower_text, core_config)
    elif args.data_name == "redirect_qa":
        assert isinstance(dataset, Dataset)
        qa_data = generate_qa_data_from_redirect_qa(dataset, args.markdown, args.probing, args.lower_text, core_config)
    else:
        raise ValueError(f"Unsupported dataset: {args.data_name}")

    if args.output_type == "jsonl":
        output_file = Path(args.output_path) / f"{split}.jsonl"
        with open(output_file, 'w') as f:
            for sample in qa_data:
                f.write(json.dumps(sample) + "\n")
        print(f"Saved {len(qa_data)} samples to {output_file}")

    elif args.output_type == "json":
        output_file = Path(args.output_path) / f"{split}.json"
        with open(output_file, 'w') as f:
            json.dump(qa_data, f, indent=2)
        print(f"Saved {len(qa_data)} samples to {output_file}")
