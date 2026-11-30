"""Скрипт для GitHub Actions: перенос релиза и тега на сквош-коммит в master при слиянии PR."""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("promote_release")


def promote_release_to_master() -> None:
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        logger.error("Переменная окружения GITHUB_TOKEN не задана.")
        sys.exit(1)

    event_path_str = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path_str:
        logger.error("GITHUB_EVENT_PATH не найден.")
        sys.exit(1)

    event_path = Path(event_path_str)
    if not event_path.exists():
        logger.error("Файл GITHUB_EVENT_PATH не существует: %s", event_path)
        sys.exit(1)

    with open(event_path, encoding="utf-8") as f:
        event = json.load(f)

    pr = event.get("pull_request")
    if not pr:
        logger.info("Событие не содержит pull_request. Пропуск.")
        return

    if not pr.get("merged", False):
        logger.info("Pull Request закрыт без слияния. Пропуск.")
        return

    base_ref = pr.get("base", {}).get("ref")
    if base_ref != "master":
        logger.info("PR был смерджен не в master, а в %s. Пропуск.", base_ref)
        return

    merge_commit_sha = pr.get("merge_commit_sha")
    repo_full_name = event.get("repository", {}).get("full_name") or os.environ.get("GITHUB_REPOSITORY")
    if not merge_commit_sha or not repo_full_name:
        logger.error("Не удалось определить merge_commit_sha или репозиторий.")
        sys.exit(1)

    logger.info("PR #%s смерджен в master. Сквош-коммит: %s", pr.get("number"), merge_commit_sha)

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github.v3+json",
    }
    api_base = f"https://api.github.com/repos/{repo_full_name}"

    # 1. Получаем список коммитов, которые были в PR
    commits_resp = requests.get(f"{api_base}/pulls/{pr['number']}/commits", headers=headers, timeout=30)
    commits_resp.raise_for_status()
    pr_commit_shas = {c["sha"] for c in commits_resp.json()}
    head_sha = pr.get("head", {}).get("sha")
    if head_sha:
        pr_commit_shas.add(head_sha)

    # 2. Получаем все теги репозитория
    tags_resp = requests.get(f"{api_base}/tags", headers=headers, timeout=30)
    tags_resp.raise_for_status()
    tags = tags_resp.json()

    # 3. Ищем теги, которые ссылались на коммиты из этой PR-ветки
    matched_tags: list[str] = []
    for tag_item in tags:
        tag_sha = tag_item.get("commit", {}).get("sha")
        if tag_sha in pr_commit_shas:
            matched_tags.append(tag_item["name"])

    if not matched_tags:
        logger.info("Ни один тег не указывал на коммиты из PR #%s. Ничего не переносим.", pr.get("number"))
        return

    logger.info("Найдены теги релиза, связанные с веткой PR: %s", matched_tags)

    # 4. Переносим каждый найденный тег на merge_commit_sha и переводим релиз в stable latest
    for tag_name in matched_tags:
        logger.info("Перенос git ref refs/tags/%s на коммит %s...", tag_name, merge_commit_sha)
        ref_resp = requests.patch(
            f"{api_base}/git/refs/tags/{tag_name}",
            headers=headers,
            json={"sha": merge_commit_sha, "force": True},
            timeout=30,
        )
        if ref_resp.status_code not in (200, 201):
            logger.error("Ошибка переноса тега %s: %s %s", tag_name, ref_resp.status_code, ref_resp.text)
            continue
        logger.info("Тег %s успешно перемещен на %s!", tag_name, merge_commit_sha)

        # 5. Обновляем соответствующий Release: снимаем prerelease и ставим make_latest=true
        rel_resp = requests.get(f"{api_base}/releases/tags/{tag_name}", headers=headers, timeout=30)
        if rel_resp.status_code == 200:
            rel_id = rel_resp.json()["id"]
            patch_resp = requests.patch(
                f"{api_base}/releases/{rel_id}",
                headers=headers,
                json={"prerelease": False, "make_latest": "true"},
                timeout=30,
            )
            if patch_resp.status_code == 200:
                logger.info("Релиз %s успешно обновлен: prerelease=False, make_latest=true!", tag_name)
            else:
                logger.warning("Не удалось обновить статус релиза %s: %s", tag_name, patch_resp.text)


if __name__ == "__main__":
    promote_release_to_master()
