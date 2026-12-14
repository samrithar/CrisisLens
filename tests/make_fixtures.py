"""Tiny hand-written fixtures for unit/smoke tests ONLY (not the evaluation corpus).
They mimic the structure of the real sources so every parser and pipeline stage can
be tested offline in seconds."""
from pathlib import Path
import json

F = Path(__file__).parent / "fixtures"
F.mkdir(exist_ok=True)

wiki_v1 = """<html><body><p>Wikipedia article '2026 Nepal flash flood', revision 1 as of 2026-08-28.</p>
<p>The 2026 Nepal flash flood was triggered by an ice-rock avalanche near the Nepal-Tibet border on August 26, 2026. The flood travelled down the Bhote Koshi River into the Trishuli River.
As of August 28, the floods had killed 389 people in Nepal, according to Nepal Police. Chitwan district recorded 137 deaths.</p>
<p>Nepal Army helicopters rescued survivors in Nuwakot district. The Nepal Red Cross distributed relief in Dhading.</p>
</body></html>"""
wiki_v2 = wiki_v1.replace("revision 1 as of 2026-08-28", "revision 2 as of 2026-09-10").replace(
    "As of August 28, the floods had killed 389 people in Nepal, according to Nepal Police. Chitwan district recorded 137 deaths.",
    "As of September 10, the floods had killed 1,377 people in Nepal and more than 5,000 remained missing, according to the NDRRMA. Chitwan district recorded 364 deaths.")
(F / "nepal_flood_2026__wikipedia__2026-08-28.html").write_text(wiki_v1)
(F / "nepal_flood_2026__wikipedia__2026-09-10.html").write_text(wiki_v2)
(F / "nepal_flood_2026__currentevents__2026-08-29.txt").write_text(
    "TITLE: Current events, 2026-08-29\nSOURCE: Wikipedia Portal:Current events\nPUBLISHED: 2026-08-29\n\n"
    "The death toll from the flash floods in Nepal rises to 579, the National Disaster Risk Reduction and Management Authority says, "
    "while Nepal Police put the number of deaths at 553. In Tibet, Chinese authorities report seven deaths and 554 people missing in Gyirong county.")
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
c = canvas.Canvas(str(F / "venezuela_eq_2026__usgs__pager_us6000t7zp.pdf"), pagesize=letter)
y = 740
for line in ["PAGER Version 4 Created: 25 June 2026", "M 7.5, La Guaira offshore, Venezuela", "Origin Time: 2026-06-24 22:05:11 UTC",
             "Estimated Fatalities: Red alert for shaking-related fatalities. High casualties are probable.",
             "There is a 42% chance of 10,000 to 100,000 fatalities.",
             "Most people in this region live in structures that are vulnerable to earthquake shaking."]:
    c.drawString(60, y, line); y -= 18
c.save()
(F / "venezuela_eq_2026__usgs__event_us6000t7zp.json").write_text(json.dumps({"type": "Feature", "properties": {
    "mag": 7.5, "magType": "mww", "place": "La Guaira offshore, Venezuela", "time": 1782338711000, "alert": "red",
    "tsunami": 0, "felt": 900, "sig": 2500, "status": "reviewed", "title": "M 7.5 - La Guaira offshore, Venezuela"},
    "geometry": {"type": "Point", "coordinates": [-66.9, 10.7, 10.0]}}))
(F / "venezuela_eq_2026__usgs__catalogue_30d.csv").write_text(
    "time,latitude,longitude,depth,mag,magType,place,id\n"
    "2026-06-24T22:04:33Z,10.30,-68.70,21.9,7.2,mww,\"Yaracuy, Venezuela\",us6000t7zo\n"
    "2026-06-24T22:05:11Z,10.70,-66.90,10.0,7.5,mww,\"La Guaira offshore, Venezuela\",us6000t7zp\n"
    "2026-06-25T03:00:00Z,10.60,-67.00,10.0,5.1,mb,\"Caracas, Venezuela\",us6000xxx1\n")
(F / "venezuela_eq_2026__wikipedia__2026-06-27.html").write_text(
    "<html><body><p>Wikipedia article '2026 Venezuela earthquakes', revision 9 as of 2026-06-27.</p><p>On 24 June 2026, "
    "a magnitude 7.2 earthquake struck Yaracuy at 22:04 UTC, followed by a magnitude 7.5 earthquake offshore La Guaira at 22:05 UTC. "
    "As of June 27, at least 1,430 people were killed in Venezuela. The USGS PAGER system estimated that the death toll could exceed 10,000. "
    "Buildings made of unreinforced masonry collapsed in Caracas and La Guaira.</p></body></html>")
print("fixtures written to", F)
