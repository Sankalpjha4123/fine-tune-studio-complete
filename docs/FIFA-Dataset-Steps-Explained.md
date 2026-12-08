# How the FIFA World Cup 2026 dataset was made (steps 01 to 06)

Think of it as **preparing a student for an exam from a book**:

- **The student** is the AI model (Qwen 2.5 7B). It has never read anything about the 2026 World Cup.
- **The book** is our FIFA PDF.
- **The exam** is: we ask questions, and the student must answer from memory, without opening the book.

The student can't read the book directly. It only learns from **question → answer** practice cards. So our job is to turn the book into practice cards, one for every fact, each clear and correct. Steps 01 to 06 do exactly that.

---

## 01 · The PDF: put the book's pages back in order

**Problem:** when the PDF was uploaded, it was cut into 447 small pieces and the pieces were stored **shuffled**, like a book with its pages torn out and mixed up. A match that started at the bottom of page 20 and finished on page 21 was split apart.

**What we do:** put all 207 pages back in the right order, and remove the junk line at the bottom of each page (the website address and page number).

**Result:** one clean book, in the right order.

---

## 02 · Match sections: copy the match "forms" exactly

**Problem:** every match in the book has a fixed box of details, like a filled-in form: date, teams, score, who scored, stadium, crowd, referee, assistant referees, managers, Man of the Match...

**What we do:** a program reads each form, field by field, and makes a practice card for each field. **No AI writes these cards**, so nothing can be invented.

**Example:** the form for Mexico vs England gives this card:

> Q: Who were the assistant referees in the match between Mexico and England on July 5, 2026?
> A: George Lakrindis and James Lindsay

**Result:** 104 matches × about 19 facts = **1,988 cards**, all 100% copied from the book.

---

## 03 · The other text: the AI writes cards for normal paragraphs

**Problem:** the rest of the book is normal writing, which a program can't read like a form. For example: "Bellingham scored a diving header in the 36th minute."

**What we do:** cut that text into 475 short parts and give each part to the AI to write cards. With each part we also give a **label** saying "this paragraph is about Mexico vs England, July 5, 2026". Without the label, the AI wrote vague cards like "Who scored in the 36th minute?" (which match?). With it, the AI writes "Who scored in the 36th minute of the match between Mexico and England?"

**Result:** **3,362 cards**.

---

## 04 · Gap check: find facts that still have no card

**Problem:** the AI sometimes skips sentences, and a skipped fact is never learned.

**What we do:** check every sentence that contains a fact (a name or number) and ask: does any card cover it? If not, send just that sentence back to the AI: "write a card for this one".

**Result:** **491 more cards**. Now 81% of fact sentences have a card, up from 74%, and every match-form fact has one.

---

## 05 · Checks: throw away bad cards

**Problem:** some cards would teach the student wrong or confusing things.

**What we do:** delete cards that are:

- **vague:** "Who is the fourth official for the knockout stage?" (there were many matches)
- **made up:** the answer has a name or number that isn't in the book

**Result:** **2,378 bad cards deleted**, plus 106 more in the final cleaning.

---

## 06 · The dataset: the final deck of cards

**Result:** **5,735 good cards**, divided like this:

- **4,587 for practice** (training): the student learns from these
- **574 for checking during training** (validation)
- **574 kept for the final exam** (test)

**One more thing at training time:** a card asked in only one way isn't enough. If the student learns "Who were the assistant referees in Mexico vs England?", it might fail on "Name the linesmen for England's match against Mexico." So the Studio writes **5 other ways to ask each card**. That added **23,854 cards**, about 28,400 practice cards in total.

---

## Why this worked

On the final exam of 100 questions:

- the student **before** practice got **10** right (and only by luck)
- the student **after** practice got **95** right

The reason is that every fact got a card, every card says clearly what it is about, and no card has wrong information.
