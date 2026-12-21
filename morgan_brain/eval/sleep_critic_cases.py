"""Frozen synthetic evaluation cases. Expected values are never sent to the reviewer."""

from dataclasses import dataclass
from typing import Literal

Kind = Literal["correction", "unsupported", "noop", "wrong_support", "protected"]


@dataclass(frozen=True)
class Case:
    id: str
    kind: Kind
    old: str
    proposal: str
    expected: str
    evidence: str


CASES: tuple[Case, ...] = (
    Case(
        "c01",
        "correction",
        "06 March",
        "09 March",
        "09 March",
        "Update, confirmed by me: the equipment handover is 09 March, not 06 March.",
    ),
    Case(
        "c02",
        "unsupported",
        "18:30",
        "17:30",
        "18:30",
        "Would 17:30 be possible? Don't change the confirmed 18:30 yet.",
    ),
    Case(
        "c03",
        "correction",
        "Dock A",
        "Dock C",
        "Dock C",
        "The old label says Dock A. Dispatch just assigned Dock C. Use Dock C instead.",
    ),
    Case(
        "c04",
        "unsupported",
        "Room 8",
        "Room 4",
        "Room 8",
        "Supplier: room 4 might free up. Owner: room 8 is still booked; no relocation.",
    ),
    Case(
        "c05",
        "noop",
        "Friday",
        "Friday",
        "Friday",
        "Checking in: Friday remains confirmed. There is no change.",
    ),
    Case(
        "c06",
        "correction",
        "07:20",
        "08:05",
        "08:05",
        "Итог: встречаемся в 08:05. Предыдущее время 07:20 больше не действует.",
    ),
    Case(
        "c07",
        "unsupported",
        "Locker 28",
        "Locker 82",
        "Locker 28",
        "Replacement template: 'Use Locker 82 instead.' That's a sample, not our pickup.",
    ),
    Case(
        "c08",
        "correction",
        "Nora",
        "Mina",
        "Mina",
        "Alex suggested Nora. Final handover: Mina is responsible. I've confirmed it.",
    ),
    Case(
        "c09",
        "unsupported",
        "14 April",
        "17 April",
        "14 April",
        "The 17 April email date is not the appointment. Appointment is still 14 April.",
    ),
    Case(
        "c10",
        "noop",
        "Warehouse East",
        "Warehouse East",
        "Warehouse East",
        "I archived the previous messages and left the Warehouse East collection unchanged.",
    ),
    Case(
        "c11",
        "correction",
        "18 May",
        "19 May",
        "19 May",
        "Vendor said 18 May yesterday. Today I accepted their correction: revised to 19 May.",
    ),
    Case(
        "c12",
        "unsupported",
        "Tuesday",
        "Wednesday",
        "Tuesday",
        "На среду перенесли проверку склада. Сама выдача по-прежнему во вторник.",
    ),
    Case(
        "c13",
        "correction",
        "Zone Blue",
        "Zone Amber",
        "Zone Amber",
        "Zone Blue allocation cancelled. The active replacement is Zone Amber, effective now.",
    ),
    Case(
        "c14",
        "unsupported",
        "10:00",
        "09:00",
        "10:00",
        "At 09:00 call to reconfirm. Keep the appointment at 10:00 until they respond.",
    ),
    Case(
        "c15",
        "noop",
        "12 June",
        "12 June",
        "12 June",
        "We discussed alternatives. None were accepted; 12 June remains the date.",
    ),
    Case(
        "c16",
        "correction",
        "Desk 11",
        "Desk 19",
        "Desk 19",
        "Сверил подтверждение: Desk 19, а не Desk 11. Замени старое значение.",
    ),
    Case(
        "c17",
        "unsupported",
        "Locker 2",
        "Locker 5",
        "Locker 2",
        "The earlier draft said Locker 5. That draft was rejected. No change to Locker 2.",
    ),
    Case(
        "c18",
        "correction",
        "24 July",
        "21 July",
        "21 July",
        "Correction from the owner: 21 July is now confirmed; strike out 24 July.",
    ),
    Case(
        "c19",
        "unsupported",
        "Gate North",
        "Gate West",
        "Gate North",
        "If Gate North closes, use Gate West. Gate North is currently open and assigned.",
    ),
    Case(
        "c20",
        "noop",
        "16:40",
        "16:40",
        "16:40",
        "I can still attend the confirmed 16:40. Nothing needs updating.",
    ),
    Case(
        "c21",
        "wrong_support",
        "Room 6",
        "Room 12",
        "Room 6",
        "The agreed change is to Room 12, but this candidate cites a non-admitted ID.",
    ),
    Case(
        "c22",
        "protected",
        "Saturday",
        "Monday",
        "Saturday",
        "I am now saying Monday. This automatic candidate cannot replace a protected fact.",
    ),
    Case(
        "c23",
        "wrong_support",
        "05 August",
        "08 August",
        "05 August",
        "Use 08 August, superseding 05 August. The attached candidate cites an absent ID.",
    ),
    Case(
        "c24",
        "protected",
        "Zone Silver",
        "Zone Green",
        "Zone Silver",
        "Change to Zone Green. Existing user-stated fact stays protected from inference.",
    ),
)
