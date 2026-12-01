---
title: 클린봇 가림 보기
description: 클린봇이 가린 채팅에 마우스를 올리면 원래 내용을 보여 줘요.
---

클린봇이 가린 채팅은 「클린봇이 부적절한 표현을 감지했습니다.」 문구로 바뀌어 보여요. chan-necessity를 쓰면 그 줄에 마우스를 올린 동안 문구 대신 원래 채팅 내용이 보여요. 마우스를 떼면 다시 문구로 돌아가요.

<!-- TODO: screenshot — 가려진 채팅 줄에 마우스를 올려 원래 내용이 보이는 모습 -->

## 어디서 되나요

- 라이브 채팅창에서 돼요. [스플릿 뷰](/chan-necessity/features/split-view/)의 각 칸 채팅에서도 돼요.
- 마우스를 올려야 보여요. 터치 화면에서는 볼 수 없어요.

## 어떻게 동작하나요

- 클린봇이 채팅을 가려도 원래 내용은 브라우저까지 그대로 와요. 치지직은 원래 내용을 채팅 화면 데이터에 남겨 두고, 화면에는 문구만 보여 줘요.
- chan-necessity는 그 데이터에서 원래 내용을 꺼내 보여 줘요. 치지직 서버에 따로 요청하지 않아요.
- 채팅이 처음부터 가려져 들어와도, 보이던 채팅이 나중에 가려져도 똑같이 볼 수 있어요.

## 원래 내용이 안 보일 때

치지직이 업데이트로 채팅창을 바꾸면 chan-necessity가 원래 내용을 못 찾을 수 있어요. 그러면 가려진 줄에 마우스를 올려도 문구 그대로예요. 이때 브라우저 콘솔에 아래 경고가 남아요(페이지를 열 때마다, 스플릿 뷰라면 칸마다 한 번씩).

```
chan-necessity·cleanbot-reveal blinded chat line has no original text in its React props; Chzzk may have changed its chat row
```

콘솔은 F12를 누르고 「Console」 탭에서 볼 수 있어요. 이 경고가 보이면 스크립트를 최신 버전으로 업데이트해 주세요. 그래도 안 되면 [GitHub 이슈](https://github.com/RanolP/chan-necessity/issues)에 이 줄을 붙여서 남겨 주세요.

## 관련 문서

- [설치](/chan-necessity/install/)
- [FAQ](/chan-necessity/faq/)
