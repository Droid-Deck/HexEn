"""Validate the portable report without results/, images, SDK or hardware."""
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


class ModeHistoryTests(unittest.TestCase):
    def test_coverage_and_timers(self):
        page = (ROOT/"docs/PERFORMANCE.html").read_text(encoding="utf8")
        template = (ROOT/"scripts/mode_history.html").read_text(encoding="utf-8-sig")
        encoded = page.split("const data=",1)[1].split(";\n",1)[0]
        self.assertEqual(page, template.replace("__METRICS__",encoded))
        self.assertNotIn("<script src", page)
        data = json.loads(encoded)
        self.assertEqual(set(data), {"A","B"})
        for f,d in data.items():
            presets = set(d["source"])
            self.assertEqual(len(presets),12)
            self.assertEqual(len(d["focus"]),25)
            self.assertEqual(len(d["studio"]),10 if f=="A" else 9)
            self.assertEqual(set(d["async"]),{k+"/"+s for k in presets for s in ("global","local")})
            for series in ("r4","r6","r7","r8","source","focus","studio"):
                if series not in ("focus","studio"):
                    self.assertEqual(set(d[series]),presets)
                for key,row in d[series].items():
                    work,med,tail,total,slow=row[:5]
                    self.assertGreater(med,0)
                    self.assertGreaterEqual(tail,med)
                    if series in ("r4","r6"):
                        self.assertEqual([total,slow],[None,None])
                    else:
                        self.assertGreaterEqual(total,med)
                        self.assertGreaterEqual(slow,tail)
                    if series=="focus":
                        self.assertNotEqual(work,key.split("/")[0])
                    else:
                        self.assertEqual(work,key)
            for study in d["studies"]:
                self.assertEqual(set(study["rows"]),presets)
                self.assertTrue(all(len(v)==4 and min(v)>0 for v in study["rows"].values()))

    def test_overview_svg(self):
        root=ET.parse(ROOT/"docs/images/hexen_performance.svg").getroot()
        self.assertEqual(root.tag,"{http://www.w3.org/2000/svg}svg")
        self.assertTrue(all("href" not in k for node in root.iter() for k in node.attrib))
