"""Optional offline provenance for the additional dialogue bank, not needed for replication.

Start the local-only llama.cpp b7300 server with Qwen3-4B-Instruct-2507
Q4_K_M. Input consists only of the fictional situations below. Cache original
generations before selecting, reviewing and editing the finite published bank.
"""

import argparse
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..common import PROFILES, write_json
from ..messages import Messages

TOPICS = {
    "morning": "朝起きてから家を出るまで。洗面、服装、朝ご飯、持ち物など",
    "travel": "通勤通学中の電車、バス、駅の乗り換え、待ち合わせの連絡",
    "meal": "食事中に届いたメッセージへの返事や、料理の感想。昼夜どちらでも使える食卓",
    "errand": "買い物中の店で、家族や友達に確認、値段や品物のメモ、選んだ理由",
    "walk": "散歩の途中。人や犬や草木の様子、街中での小さな発見、目印",
    "chore": "家の中で家事をしながら家族へ連絡、料理の下準備や片付けのメモ",
    "chat": "仲のいい友達や家族とのチャット。お誘い、雑談、相談、近況、遊びの話",
    "rest": "家で一息ついている。身近なものの感想、好きな番組、明日の用事、思い出",
    "evening": "夜、自宅で寝る前。家の中での出来事や、明日の準備、家族にひと言",
    "meet": "打ち合わせ中。次の議題、メモ、日程、役割、質問。職種や在宅かを限定しない",
    "office": "さまざまな職場で共通の作業中。資料整理、進捗や連絡。職種や在宅かを限定しない",
    "hobby.read": "趣味の読書中。読書会の友人に読んだ本や図書館の話、自分のためのメモ",
    "hobby.music": "楽器の個人練習と合奏に関心がある。曲名や歌詞や楽器名を出さず練習の相談",
    "hobby.bread": "趣味のパン作り。家庭で焼くパンや道具、誰かへのおすそわけ、試食の感想",
    "hobby.plants": "家庭菜園、鉢植えやハーブの世話を楽しむ人。四季共通の話題",
    "hobby.photo": "趣味で写真を撮る。写真の受け渡し、現像、試してみたいこと、機材",
    "hobby.run": "ランニングの趣味。走るコースや持ち物、次の練習、過去の記録のこと",
}
for person in PROFILES.values():
    TOPICS["work." + person.work] = (
        person.role
        + "の"
        + (
            "研究や実習中。大学生"
            if person.pattern == "study"
            else "仕事中。同僚への業務連絡や自分用のメモ"
        )
    )
ANGLES = (
    "見つけたことをさりげなく伝える",
    "誰かに一つ確認する",
    "準備や段取りの相談",
    "ちょっとした感想や気づき",
    "自分だけが読むメモや覚え書き",
    "相手を気遣う",
    "細かい点の変更や提案",
    "手元にあるものの話",
    "また別の機会にやりたいこと",
    "質問を受けて答える",
    "写真を送るときの短い説明",
    "予定や約束の話題",
    "うまくいった工夫",
    "前にしたことを振り返る",
    "進み具合を知らせる",
    "気になったことをメモ",
    "具体的な選択肢を比べる",
    "次にすることを伝える",
)
SOCIAL = (
    "親しい相手に。気取らず口語で。",
    "簡潔に。語尾は自然にばらけさせる。",
    "相手にやわらかく伝える。",
    "相手とのやりとりを一部だけ書く。",
)
SYSTEM = (
    "スマホのメッセージの例文を日本語で18件書く。各行は別の日の話。"
    "例のように具体的な状況がわかる自然な言い方で、話題も表現も毎回変える。"
    "日常の連絡や相談、メモに使える文章だけを1行ずつ。各行は20〜45文字。"
    "詩的な描写、番号、人名、企業名、日時、絵文字、英語、説明は入れない。"
)


def job(inputs):
    index, topic, target = inputs
    file = target / f"{index:04d}-{topic}.json"
    if file.exists():
        return
    r = random.Random(672901 + index)
    focus = r.sample(ANGLES, 3)
    style = r.choice(SOCIAL)
    helper = Messages(next(iter(PROFILES.values())), "2031")
    helper.r = r
    examples = "\n".join(helper.draw(topic) for _ in range(5))
    instruction = (
        f"場面は{TOPICS[topic]}。\n例\n{examples}\n"
        f"この例を参考にして違う内容を18件。{style} {'、'.join(focus[:2])}など。"
    )
    prompt = (
        "<|im_start|>system\n"
        + SYSTEM
        + "<|im_end|>\n<|im_start|>user\n"
        + instruction
        + "<|im_end|>\n<|im_start|>assistant\n"
    )
    request = dict(
        prompt=prompt,
        seed=672901 + index,
        temperature=0.71,
        top_k=24,
        top_p=0.90,
        repeat_penalty=1.04,
        n_predict=520,
        stop=["<|im_end|>"],
        cache_prompt=True,
    )
    endpoint = "http://127.0.0.1:32642/completion"
    req = urllib.request.Request(
        endpoint, data=json.dumps(request).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=900) as res:
        response = json.load(res)
    write_json(
        file,
        dict(
            topic=topic,
            instruction=instruction,
            text=response["content"],
            stats=response["timings"],
            seed=request["seed"],
        ),
        exclusive=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--limit", type=int, default=132)
    args = parser.parse_args()
    weighted = list(TOPICS) + [
        "meal",
        "travel",
        "chat",
        "chat",
        "errand",
        "chore",
        "walk",
        "rest",
        "meet",
        "office",
        "rest",
        "evening",
        "morning",
        "meal",
        "chore",
    ]
    random.Random(9267).shuffle(weighted)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for i, _ in enumerate(
            pool.map(job, ((i, weighted[i % len(weighted)], args.cache) for i in range(args.limit)))
        ):
            if i % 25 == 0:
                print(f"batch {i}", flush=True)


if __name__ == "__main__":
    main()
