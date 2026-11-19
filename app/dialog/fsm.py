"""FSM-движок кнопочных сценариев (Ф-05): шаги, кнопки, валидация, «назад», «отмена».

Сценарий — набор именованных шагов. У шага две функции:
`prompt` рисует вопрос (нужно и для «назад»), `handle` разбирает ответ и говорит, куда дальше.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING

from app.dialog.messages import Button, Outgoing
from app.dialog.repo import AccountInfo
from app.dialog.state import DialogState

if TYPE_CHECKING:
    from app.dialog.services import DeltaSink, Recipient, Services

BACK = "nav:back"
CANCEL = "nav:cancel"


@dataclass
class Ctx:
    state: DialogState
    account: AccountInfo
    services: "Services"
    recipient: "Recipient"
    today: date
    text: str = ""
    button: str | None = None
    # Стриминг ответа базы знаний в канал (виджет); None — канал ждёт целый ответ
    on_delta: "DeltaSink | None" = None
    # Уверенность ответа базы знаний — пишется в журнал вместо уверенности интента
    confidence: float | None = None

    @property
    def answer(self) -> str:
        """Значение ответа: данные кнопки без префикса шага или введённый текст."""
        if self.button and self.button.startswith("step:"):
            return self.button.split(":", 2)[2]
        return self.text.strip()


@dataclass
class Transition:
    next: str | None = None  # следующий шаг; None вместе с finish — конец сценария
    replies: list[Outgoing] = field(default_factory=list)
    finish: bool = False
    error: str | None = None  # некорректный ввод: повторить шаг с этим пояснением
    then: str | None = None  # после завершения сразу запустить другой сценарий


Prompt = Callable[[Ctx], Awaitable[Outgoing]]
Handler = Callable[[Ctx], Awaitable[Transition]]


@dataclass(frozen=True)
class Step:
    prompt: Prompt
    handle: Handler


@dataclass(frozen=True)
class Scenario:
    name: str
    first: str
    steps: dict[str, Step]
    # Персональная операция: нужна привязка через SSO и согласие на обработку ПДн
    personal: bool = False


def step_button(step: str, value: str, text: str) -> Button:
    return Button(text, f"step:{step}:{value}")


def nav_row(back: bool = True) -> list[Button]:
    row = [Button("Отмена", CANCEL)]
    if back:
        row.insert(0, Button("← Назад", BACK))
    return row


@dataclass
class StepOutcome:
    replies: list[Outgoing]
    finished: bool  # сценарий завершился (успешно или отменён)
    cancelled: bool = False
    scenario: str | None = None  # какой сценарий завершился
    then: str | None = None


class FsmEngine:
    def __init__(self, scenarios: dict[str, Scenario]) -> None:
        self.scenarios = scenarios

    async def start(self, name: str, ctx: Ctx) -> StepOutcome:
        sc = self.scenarios[name]
        st = ctx.state
        st.scenario, st.step, st.data, st.history = name, sc.first, {}, []
        return StepOutcome([await self._prompt(sc, ctx)], finished=False)

    async def feed(self, ctx: Ctx) -> StepOutcome:
        st = ctx.state
        sc = self.scenarios[st.scenario] if st.scenario else None
        if sc is None or st.step is None:
            self.reset(st)
            return StepOutcome([], finished=True, cancelled=True)

        if ctx.button == CANCEL:
            name = st.scenario
            self.reset(st)
            return StepOutcome(
                [Outgoing("Действие отменено.")], finished=True, cancelled=True, scenario=name
            )
        if ctx.button == BACK:
            if st.history:
                st.step = st.history.pop()
            return StepOutcome([await self._prompt(sc, ctx)], finished=False)
        # Нажата кнопка другого шага (старое сообщение) — просто повторяем текущий
        if ctx.button and ctx.button.startswith("step:") and ctx.button.split(":")[1] != st.step:
            return StepOutcome([await self._prompt(sc, ctx)], finished=False)

        tr = await sc.steps[st.step].handle(ctx)
        if tr.error:
            prompt = await self._prompt(sc, ctx)
            prompt.text = f"{tr.error}\n\n{prompt.text}"
            return StepOutcome([*tr.replies, prompt], finished=False)
        if tr.finish or tr.next is None:
            name = st.scenario
            self.reset(st)
            return StepOutcome(tr.replies, finished=True, scenario=name, then=tr.then)
        st.history.append(st.step)
        st.step = tr.next
        return StepOutcome([*tr.replies, await self._prompt(sc, ctx)], finished=False)

    @staticmethod
    def reset(st: DialogState) -> None:
        st.scenario, st.step, st.data, st.history = None, None, {}, []

    @staticmethod
    async def _prompt(sc: Scenario, ctx: Ctx) -> Outgoing:
        return await sc.steps[ctx.state.step].prompt(ctx)  # type: ignore[index]
