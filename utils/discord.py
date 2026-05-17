# -*- coding: utf-8 -*-
"""
디스코드(Discord) 웹훅 실시간 매매 알림 유틸리티 모듈

봇의 기동 상태, 실시간 포지션 진입/청산 내역, 킬 스위치 발동 상황 등을 
디스코드 채널로 실시간 비동기 전송하여 원격 모니터링이 가능하게 돕습니다.
"""

import os
import aiohttp
import logging
from typing import Optional

logger = logging.getLogger(__name__)

async def send_discord_message(webhook_url: Optional[str], text: str):
    """
    디스코드 웹훅 URL로 비동기 텍스트 알림 메시지를 전송합니다.
    
    Args:
        webhook_url (str): 디스코드 채널 웹훅 URL
        text (str): 전송할 마크다운 포맷팅 텍스트 메시지
    """
    if not webhook_url:
        logger.debug("[Discord] 웹훅 URL이 설정되지 않아 알림 전송을 건너뜁니다.")
        return

    payload = {"content": text}
    try:
        # 비동기 HTTP 커넥션 풀을 사용하여 디코 채널에 POST 요청 전송
        async with aiohttp.ClientSession() as session:
            async with session.post(webhook_url, json=payload) as resp:
                if resp.status not in [200, 204]:
                    err_txt = await resp.text()
                    logger.error(f"[Discord] 알림 실패 (Status: {resp.status}) -> {err_txt}")
                else:
                    logger.debug("[Discord] 알림 메시지 전송 성공")
    except Exception as e:
        logger.error(f"[Discord] 알림 전송 중 예외 발생: {e}", exc_info=True)