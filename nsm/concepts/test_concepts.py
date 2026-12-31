"""python -m unittest nsm.concepts.test_concepts"""

from __future__ import annotations

import re
import unittest
from collections import defaultdict

from nsm.concepts import (BASIC, BASIC_SIZE, FRAMES, SIZE_BANDS, Card, Concepts, Deeper, audit,
                          level_of, usage)
from nsm.concepts.__main__ import outputs, problems


class Cards(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.concepts = Concepts.load()
        cls.use = usage(cls.concepts)

    def test_no_problems(self) -> None:
        self.assertEqual(problems(self.concepts, self.use), [])

    def test_levels_follow_the_molecules(self) -> None:
        levels = self.concepts.levels
        self.assertEqual(levels["eat"], 1)            # primes only
        self.assertEqual(levels["food"], 2)           # {eat}
        self.assertEqual(levels["fruit"], 3)          # {food}, {plant}
        self.assertEqual(levels["apple"], 4)          # {fruit}, {tree}

    def test_a_level_is_the_size_of_what_a_card_stands_on(self) -> None:
        c = self.concepts
        self.assertEqual(c.sizes["food"], c.own_size(c.cards["food"]) + c.own_size(c.cards["eat"]))
        for cid, level in c.levels.items():
            band = 1 + sum(c.sizes[cid] > top for top in SIZE_BANDS)
            below = [c.levels[b] for b in c.below(cid)]
            self.assertGreaterEqual(level, max(below, default=0), cid)
            if level != BASIC:
                self.assertEqual(level, max([band, *below]), cid)

    def test_a_basic_frame_is_small_and_stands_on_basic_frames(self) -> None:
        c = self.concepts
        for cid, level in c.levels.items():
            basic = (c.cards[cid].area == FRAMES and c.sizes[cid] <= BASIC_SIZE
                     and all(c.levels[b] <= BASIC for b in c.below(cid)))
            self.assertEqual(level == BASIC, basic, cid)
        self.assertEqual(c.levels["have"], BASIC)
        self.assertGreater(c.levels["try"], c.levels["intend"])   # «try» names {intends}

    def test_a_frame_is_an_operator_the_card_does_not_name(self) -> None:
        c = self.concepts
        cards = {"a": Card("a", "people", ("someone {has:have} it",), ("have",), frames=("have",)),
                 "b": Card("b", "people", ("someone",), frames=("a",)),
                 "have": c.cards["have"]}
        broken = Concepts(cards, c.areas, c.primes, c.words, c.phrases, {})
        broken._check()
        self.assertEqual(broken.errors, ["a: frames have, which it names or is",
                                         f"b: frames a, which is no card of {FRAMES}"])

    def test_a_record_is_at_its_highest_concept(self) -> None:
        self.assertEqual(level_of([], self.concepts), 0)
        self.assertEqual(level_of(["apple"], self.concepts), 4)
        self.assertEqual(level_of(["eat", "apple", "food"], self.concepts), 4)
        self.assertEqual(level_of(["no such id"], self.concepts), 0)

    def test_words_outside_the_primes(self) -> None:
        outside = self.concepts.outside
        self.assertEqual(outside("people {eat} it"), [])
        self.assertEqual(outside("people eat it"), ["eat"])
        self.assertEqual(outside("for a long time, {trees:tree} {grow}"), [])
        self.assertEqual(outside("it is long"), ["long"])       # a prime only in «a long time»
        self.assertEqual(outside("someone can't do it"), [])
        self.assertEqual(outside("this someone's {hand}s"), [])

    def test_a_cycle_and_a_missing_card_fail(self) -> None:
        c = self.concepts
        cards = {"a": Card("a", "people", ("{b}",), ("b",)),
                 "b": Card("b", "people", ("{a} and {nowhere}",), ("a", "nowhere"))}
        broken = Concepts(cards, c.areas, c.primes, c.words, c.phrases, {})
        broken._check()
        self.assertTrue(any(e.startswith("cycle: ") for e in broken.errors))
        self.assertIn("b: needs nowhere, which has no card", broken.errors)

    def test_a_deeper_explication_comes_with_what_it_names(self) -> None:
        """A card said again with higher cards: at the level of the highest
        of them and its own, after all of them in the level; the card's own
        explication keeps its level."""
        c = self.concepts
        self.assertGreaterEqual(sum(map(len, c.deeper.values())), 68)
        for cid, found in c.deeper.items():
            for d in found:
                self.assertEqual(c.deeper_level(d),
                                 max(c.levels[n] for n in (cid, *d.needs)), d.key)
                self.assertGreater(c.deeper_depth(d), max(c.depth[n] for n in (cid, *d.needs)))
        surprised = c.deeper["surprised"][0]
        self.assertIn("expect", surprised.needs)
        self.assertEqual(c.deeper_level(surprised), max(c.levels["expect"], c.levels["surprised"]))

    def test_a_deeper_explication_must_say_something_else(self) -> None:
        c = self.concepts
        ice = c.cards["ice"]
        deeper = {"ice": (Deeper("ice", ("something",), ()),
                          Deeper("ice", ice.explication, ice.needs),
                          Deeper("ice", ("it is {ice}, {cold}",), ("ice", "cold")),
                          Deeper("ice", ("people eat it, {nowhere}",), ("nowhere",)))}
        broken = Concepts(c.cards, c.areas, c.primes, c.words, c.phrases, {}, deeper=deeper)
        broken._check_deeper()
        self.assertEqual(broken.errors, [
            "deeper ice: names no card, so it is no deeper",
            "deeper ice: says what is said already",
            "deeper ice: names ice, which stands on ice",
            "deeper ice: not primes: eat — «people eat it, {nowhere}»",
            "deeper ice: needs nowhere, which has no card"])

    def test_every_said_card_is_explained(self) -> None:
        drafts = [c for c in self.concepts.cards if self.use.scenes[c]
                  and self.concepts.cards[c].draft]
        self.assertEqual(drafts, [], "a concept the scenes say needs an explication")

    def test_a_definition_names_only_defined_cards(self) -> None:
        """A definition record says its molecules as words the reader
        already has: «a {woman}» explains nothing while "woman" is a
        draft (retrospective 2 G)."""
        cards = self.concepts.cards
        named = sorted({(c.id, m) for c in cards.values() if not c.draft
                        for m in c.needs if cards[m].draft})
        self.assertEqual(named, [], "explicate the draft, or say it in primes")

    def test_pictures_and_tables_are_current(self) -> None:
        found = audit(self.concepts, self.use)
        for path, text in outputs(self.concepts, self.use, found).items():
            with self.subTest(path=path.name):
                self.assertEqual(path.read_text(encoding="utf-8"), text,
                                 f"{path.name} is stale: python -m nsm.concepts --draw")

    # The coupling rules (docs/proposals/expansion.md §4) as ratchets: what
    # breaks them may only shrink, and the numbers here with it.
    # Retrospective 2 counted 147 cards said by one pack.
    # 139 since the audit draws 40 talks of each kind: «передумала» of a
    # group talk, said by talks only, was not seen in 40 talks in all.
    # 144 with the cards of a word as it is written (capital letter, the
    # Latin and Cyrillic alphabets, diacritic, ASCII): only the spelling
    # records say them yet
    # 142 since the clock records grew: sit is also said by words
    # («sit down» drawn there), and the later samples shifted by one;
    # 146 with owner, customer and workshop: only the pack business says
    # them yet (the second packs of docs/proposals/organizations.md §6
    # take them back), and its two scenarios shift the samples: answer
    # and brush_teeth for carol
    # 138 with the symbolic world ids: their `says` (add, subtract,
    # divide, power, decimal, space, turn) are now said outside one pack
    # 134 with the whole symbolic catalogue: `latin` is said by its
    # copy_letters records too, not by spelling alone
    # 125 with the records of what it knows (core/about.py): a card asked
    # about is said outside its own pack
    # 155 with the book senses (nsm/lexicon/senses.yaml): 65 of them have
    # the name of an object or an action the scenes say («knife», «bottle»,
    # «frog»), so the scenes of one pack say their cards now
    # Map legends and more containers bring two of these into another pack.
    # 153 with places said where they are (#518): the senses left out and
    # the new words shift the samples; 11 cards leave the set (hammer, pen,
    # whip, weather) and 15 join it (beetle, mouse, cosine, republic)
    # 154 with the reasoning records widened: twice the people records say
    # «young» and the business scenes «hire» in only their own packs, and
    # «examine» joins a second
    # 154 with the transfer records: generalize, kind_of and most are said
    # there first, and tomorrow and yesterday leave the set (their notes)
    # 185 with their pools from the book senses: 36 cards no scene said
    # before (axe, steel, trout, sill) are said by the analogies and the
    # transfers alone; bar, beetle, mouse, window and most leave the set
    # 186 with both on main: the people records' «young» and «hire» too
    # A full translation per source scenario makes its second use visible
    # even when a flat sample of forty translations misses the whole plot.
    # 171 with the cards of the structured records (data_table, row,
    # table_column, data_field, data_file): their definitions say two
    # cards that one pack alone said before
    # 181 with the read records: the data cards, «most», and words their
    # columns and values say (birth, empty, hall, kitchen, lamp, pet,
    # task) are said by the structured records alone
    # 185 with the transform records: height, member and plane too
    # 182 with the convert records, whose tables other packs' words share
    # 183 with the repair records: «mistake» too
    # 184 with repair records drawn valid and broken half and half: «height»
    # 183 with the languages people speak in the structured tables
    # 182 with people told as text, whose words other packs say
    # 183 with the repair wordings that pair a check with its answer: the
    # records drawn anew show a table with a «pet» column, which no other
    # pack says
    ONE_PACK = 183
    ISLANDS = set()

    def test_cards_said_by_one_pack_only_shrink(self) -> None:
        n = len(audit(self.concepts, self.use).one_pack)
        self.assertLessEqual(n, self.ONE_PACK, "a card said by one pack: say it in a second")
        self.assertEqual(n, self.ONE_PACK, f"fewer cards said by one pack: ONE_PACK = {n}")

    def test_translations_cover_rare_actions(self) -> None:
        # Only reach_by_chair says this. A flat sample missed it after
        # two unrelated stories were added to the pool.
        self.assertLessEqual({"tasks", "translate"}, self.use.packs["jump"])
        self.assertIn("jump", self.use.by_scenario["translate:reach_by_chair"])
        self.assertIn("translate:put_and_take", self.use.by_scenario)
        self.assertNotIn("jump", self.use.by_scenario["translate:put_and_take"])

    def test_islands_only_shrink(self) -> None:
        held = audit(self.concepts, self.use).held
        # the frames lie below every other area: nothing can hold them from below
        islands = {a for a, partners in held.items() if len(partners) < 2 and a != FRAMES}
        self.assertLessEqual(islands, self.ISLANDS, "an area held from below by fewer than "
                             "two areas, outside its home packs")
        self.assertEqual(islands, self.ISLANDS, f"fewer islands: ISLANDS = {sorted(islands)}")

    def test_a_home_pack_does_not_hold_its_area(self) -> None:
        found = audit(self.concepts, self.use)
        self.assertEqual(found.home["figurative"], ["figure"])
        def pairs(names: set[str]) -> set[tuple[str, str]]:
            """(figurative, another area) said together in these scenarios."""
            out = set()
            for name in names:
                areas = {self.concepts.area_of(i) for i in self.use.by_scenario[name]}
                if "figurative" in areas:
                    out |= {("figurative", a) for a in areas - {"figurative"}}
            return out
        figure = {n for n, p in self.use.pack_of.items() if p == "figure"}
        only_home = pairs(figure) - pairs(set(self.use.pack_of) - figure)
        self.assertTrue(only_home, "the figure records hold pairs no story holds")
        self.assertFalse(only_home & set(found.matrix))


class SaidWords(unittest.TestCase):
    """`world.yaml` credits a scene with the cards its ids say; a card that
    only templates say must be said by one of them, in English, or the
    audit counts a word the text never has: `like_park` said prefer as
    "liked the park more", `go_work` force and obey as "went in to work"
    (retrospective 2 G)."""

    # said by the word of the one in a role, not by the template: "the
    # boss", "the cat", "a flower", "a pill", "a seed"
    BY_ROLE = {"boss", "cat", "flower", "pill", "seed"}
    # English forms a card id does not begin: "teeth"; and the American
    # spelling the texts use, "neighbor", "favor"
    FORMS = {"tooth": ("teeth",)}

    @staticmethod
    def words(lang, template: str) -> set[str]:
        """The fixed words of a template and every form of its verbs."""
        found = set(re.findall(r"[a-z']+", re.sub(r"\{[^}]*\}", " ", template).lower()))
        for key in re.findall(r"\{V:([^:}]+)", template):
            for form in lang.verbs.get(key, {}).values():
                for text in form.values() if isinstance(form, dict) else [form]:
                    found |= set(re.findall(r"[a-z']+", str(text).lower()))
        return found

    @classmethod
    def says(cls, card: str, words: set[str]) -> bool:
        if any(form in words for form in cls.FORMS.get(card, ())):
            return True

        def part(p: str) -> bool:
            stems = {p, p.replace("our", "or"), p[:-1] if p[-1] in "ey" else p}
            return any(w.startswith(s) for w in words for s in stems)
        return all(part(p) for p in card.split("_") if len(p) > 2)

    def test_a_card_only_templates_say_is_said_by_one(self) -> None:
        from nsm.core.realize import Language
        concepts, lang = Concepts.load(), Language.load("en")
        ids = defaultdict(list)
        for wid, said in concepts.world.items():
            for item in said:
                if item in concepts.cards:
                    ids[item].append(wid)
        unsaid = []
        for card, wids in sorted(ids.items()):
            templates = [lang.templates.get(w) for w in wids]
            if card in self.BY_ROLE or any(t is None for t in templates):
                continue                    # an object, a trait or a record says it too
            words = set().union(*(self.words(lang, t) for found in templates
                                   for t in ([found] if isinstance(found, str) else found)))
            if not self.says(card, words):
                unsaid.append(f"{card} ({', '.join(wids)})")
        self.assertEqual(unsaid, [], "say the word in a template, or map the id to what it says")


class StoryWords(unittest.TestCase):
    """A card's definition explains the word the stories say."""

    def test_release_counts_match_phrases_and_alternatives_once_per_record(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest import mock

        from nsm import concepts
        from nsm.core import meaning
        entries = [SimpleNamespace(id="phrase", word="to see a child", also=("kid",)),
                   SimpleNamespace(id="empty", word="to be", also=()),
                   SimpleNamespace(id="absent", word="pear", also=())]
        rows = [("story", "train", "She saw children. Kid, kid."), ("story", "train", "kids"),
                ("story", "train", "see"), ("story", "train", "child"),
                ("meaning", "train", "kid"), ("story", "valid", "kid")]
        with TemporaryDirectory() as tmp, mock.patch.object(concepts, "RELEASE", Path(tmp)), \
                mock.patch.object(meaning, "entries", return_value=entries):
            path = Path(tmp) / "en" / "records.yaml"
            path.parent.mkdir()
            path.write_text("".join(f"\n- type: {kind}\n  split: {split}\n  text: {text}\n"
                                    for kind, split, text in rows), encoding="utf-8")
            self.assertEqual(dict(concepts.release_counts()), {"phrase": 2, "empty": 4, "absent": 0})

    def test_a_word_of_also_is_asked(self) -> None:
        from nsm.core import meaning
        from nsm.core.realize import Language
        asked = {word: text for e, word, text in meaning.records(Language.load("en"))
                 if e.id == "mother"}
        self.assertEqual(set(asked), {"mother", "Mom"})
        self.assertTrue(asked["Mom"].split("\n")[1].startswith("< Mother. A woman."))

    def test_a_role_word_no_definition_explains(self) -> None:
        from dataclasses import replace
        from unittest import mock

        from nsm.core import meaning
        self.assertEqual(meaning.unnamed("en"), [])
        bare = tuple(replace(e, also=()) for e in meaning.entries("en"))
        with mock.patch.object(meaning, "entries", lambda code: bare):
            self.assertTrue(any("«Mom» (mother)" in p for p in meaning.unnamed("en")))


if __name__ == "__main__":
    unittest.main()
