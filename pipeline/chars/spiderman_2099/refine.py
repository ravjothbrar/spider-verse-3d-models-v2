"""Spider-Man 2099 finishing pass: panel edges, blades and cloth re-surfaced in place, all maps repainted from traced outlines.

    python3 pipeline/chars/spiderman_2099/refine.py            (about 3 min, one core)

Input is the committed sculpt (git show bb14404:models/spiderman_2099.glb), output models/spiderman_2099.glb. Topology and UVs are
untouched. Every marking is a polygon in millimetres in one or more orthographic views (yaw, elevation); signed distances to those
polygons drive the paint, the reveal lines and the normal-map bevels, so all three always line up.
"""
import io, subprocess, sys, types
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT/"pipeline"))
from glbio import GLB

# ---------------------------------------------------------------- outlines (mm)
import numpy as np
"""Marking outlines traced from the sculpted relief: orthographic views (azimuth, elevation) -> polygons in mm (u right, v up)."""
def mir(c, half, both=True):                      # mirror a half outline [(d,v)..] about u=c
    return [(c + d, v) for d, v in half] + ([(c - d, v) for d, v in half[::-1]] if both else [])
LO, HI = -400, 1200
# ---------------------------------------------------------------- mask
HEAD = {
 (-2.5, 0): ([
   [(-33,1024.5),(-27,1023.5),(-15,1011),(-5,998),(1,989.5),(4.7,983),(4.6,967),(3.5,965.3),(1,967),(-10,981),(-20,995),(-28,1006),(-32,1009),(-32.8,1004),(-32,992),(-29.5,980),(-25,972),(-15,966.7),(-3,964.5),(-1,959),(1.2,947),(4,935),(9.7,915.5),(8.7,912.3),(6.2,912.3),(3.5,919),(-1.5,930),(-5.5,940),(-8,951),(-9.5,953.6),(-20,954.3),(-26,963),(-31,975),(-34,990),(-60,1005),(-60,1024)],
   [(48,1026.5),(45,1028),(35,1011.5),(26,997),(19.3,983.5),(20,967),(21.2,965.6),(30,979),(40,997.5),(48,1010),(49.5,1005),(49.8,985),(46.5,974.5),(40,970),(27,965.5),(25.5,961),(23,945),(19.3,928),(15.4,915),(16.7,912),(19.5,912),(22.5,920),(27,935),(31,950),(32.5,956),(42,957),(46,965),(50,975),(75,990),(75,1024)],
   [(-60,1024),(-60,1030),(-29,1037),(-25,1039),(-20,1042),(-15,1039.5),(-12,1035),(-10,1030),(-10.5,1025),(-12.5,1021),(-17,1026),(-22,1030.2),(-28.5,1031.5),(-31,1029),(-31.5,1023)],
   [(75,1024),(75,1030),(43.5,1038),(40,1041),(34,1044),(30.5,1041),(28.5,1035),(29,1028),(31.5,1021.3),(35,1026),(39,1031),(42.5,1033.3),(45,1031),(45.5,1025)]], []),
 (-62.5, 0): ([
   [(51,911.8),(49.3,914),(48.7,935),(50,953.3),(48,954.7),(40,954.7),(34,954),(29.5,958.5),(23,967),(14.5,979),(9.5,990),(6.3,1003),(5.1,1016),(5.7,1026),(8.5,1033.5),(15,1039),(24,1042),(33,1041.4),(42,1037.5),(50,1031),(54.3,1025),(55.5,1020),(50,1024),(42,1028.7),(33,1031),(24,1032.3),(18.5,1031.2),(16,1028),(17.5,1024.8),(24,1023.5),(33,1020.5),(41,1016.3),(50,1009.5),(58,1001.5),(64,993.5),(69,985),(70.2,981),(66,966.2),(63.3,965.8),(56,980),(50,989.5),(43,998),(36,1003),(29,1006.5),(20,1008.5),(18,1002),(19,990),(20.5,981),(24,976),(30,971),(38,967.7),(50,965.3),(57,964.6),(58.8,962),(57,950),(55,935),(53,914)]], []),
 (57.5, 0): ([
   [(-38.7,912),(-36,912.8),(-35.3,930),(-36.5,953.5),(-35,955.6),(-28,957),(-20.3,956.7),(-13,963),(-5,973),(1,983.5),(4.7,997),(6.3,1010),(5.8,1027),(2,1036),(-5,1041.5),(-14,1044.2),(-22,1043),(-31,1039),(-39,1033),(-42.3,1027),(-43.8,1021),(-37,1026),(-28,1030.5),(-18,1034),(-9,1034.5),(-6,1031.5),(-8,1027),(-19,1024.3),(-30,1019.3),(-42,1009.5),(-50,998.5),(-57,984.5),(-57.7,981),(-53.3,966.5),(-52,965.8),(-47,975),(-40,987),(-32,997.5),(-24,1004.5),(-15,1009),(-7.5,1011.5),(-6.3,1003),(-7,984.5),(-14.5,974),(-25,970),(-34,967),(-44,964.6),(-45.5,962.5),(-44,952),(-42,940),(-40.3,925),(-39.7,914)]], [])}
# ---------------------------------------------------------------- chest emblem (front view 27 deg)
BARS_L = [(-28,889.5),(-45,880),(-61,868.5),(-71,859),(-68,853),(-47,832),(-25,808),(-1,781.5),(3.5,785.5),(-20,811),(-40,834.5),(-58.5,856.5),(-46,866.5),(-20,881.5),(-20,892)]
BARS_R = [(65,888),(76,880.5),(92,867),(107,851),(98,839),(75,814.5),(55,795),(40,779.5),(37,784.5),(55,804),(75,824),(96.5,849.5),(80,862.5),(60,878),(57,888)]
BODY = [(20,884),(28,873.5),(37,869),(60,851.5),(77.5,837.5),(60,819.5),(32.5,790.5),(29,792.3),(37.5,771.5),(19.5,751.5),(2.3,773),(12.3,792.3),(9.5,791.5),(-10,814),(-36.5,841.5),(-20,855),(3,871),(9,874.5)]
BODY_H = [[(8.8,862.8),(4,864),(-10,855.5),(-27.3,841),(-15,827.5),(9,801.3),(12.5,800.3),(14,805),(13.5,822),(10,830),(6.7,840),(8,851)],
          [(33,861.5),(38,862.8),(50,853),(68.8,838),(50,818),(31.5,800.3),(28,800.8),(27.5,812),(29,823),(33.5,832),(35.5,841),(34.3,851)],
          [(20,791.5),(14.8,785.5),(10,775.3),(19.6,767),(30.7,775.5),(26,786)]]
LEG_IL = [(-7,780),(-3.2,770.5),(-3,767),(-12.3,757),(-11.3,741),(-10,727),(-6.8,717),(-5.5,700),(-4.7,680),(-3,660),(-1.6,637),(-1.4,626),(-7,630.5),(-9.3,637),(-10,655),(-11,680),(-14,705),(-16,728),(-20,745),(-22.5,762)]
LEG_OL = [(-42.5,771),(-26.5,761.5),(-27,755.5),(-25,741),(-22,728),(-20.3,716),(-17.5,690),(-15.3,670),(-13,652),(-10,639),(-10.5,636.5),(-19.5,643),(-20,651),(-21.5,668),(-24,690),(-28,714),(-30,732),(-36,752)]
LEG_IR = [(46,778),(42.5,769.5),(52,755),(50,742),(44,725),(41,702),(38,679),(35.5,655),(33.5,636),(32.6,625),(40,632),(40.6,645),(42.5,665),(45.5,688),(49,712),(52,729),(58,747),(60.2,757.5),(54,768)]
LEG_OR = [(79.5,765.8),(76.5,766.8),(61,758.7),(63,748),(57.5,726),(54,702),(50.5,684),(47.5,662),(44.5,643),(40.3,633.5),(50.8,642.5),(52,655),(54.8,682),(60,709),(63,728),(71,744),(75.2,755)]
MC = 19.5
M = mir(MC, [(0,740.5),(12.5,752.5),(18,762.5),(26.8,750),(26.3,738),(23.5,727),(8,716.5),(13.2,729.5),(19.2,737.5),(19.5,744),(16.6,748.2),(0,729)])
YO_L = [(LO,HI),(-28,HI),(-28,891.5),(-47,883.5),(-64,873),(-79.3,861),(-77,856),(-60,836),(-40,813.5),(-20,793.5),(-12.3,781),(-14.8,769.5),(-30,785),(-47,801),(-70,824.5),(-85,841.5),(-97,853.5),(-102,858.5),(-107,858),(-112.5,865),(-120,867.5),(LO,890)]
YO_R = [(400,HI),(68,HI),(68,888.5),(74,886.5),(90,873),(105,860.5),(115.7,850),(112,844),(102,832),(80,811.5),(62,794.5),(51.5,781.5),(53.3,767.8),(61,776),(80,794.5),(100,811.5),(115,825.5),(128,838),(134,842.3),(138,842),(144,847.5),(162,846.5),(400,846)]
# ---------------------------------------------------------------- back emblem (rear view 207 deg), painted + normal-mapped
BC = -8
b10 = lambda half: [mir(BC, half, False), mir(BC - 0, [(-d, v) for d, v in half], False)]
BACK = (sum((b10(h) for h in (
   [(20,790.5),(15.5,795.5),(67.5,853.5),(27,891),(27,HI),(37,HI),(37,895),(81.5,853.5),(60,829.5),(40,808.5)],
   [(26.5,790.5),(23,778.5),(31.5,766),(29.5,740),(25,711),(22,680),(20.5,655),(20.5,632),(27.5,646),(30,680),(33.5,706),(36.5,729),(43,763)],
   [(62,781),(45.8,771.5),(46.5,765),(44.5,750),(41,735),(38,700),(35.5,686),(33,668),(30,647),(39.5,656),(41,668),(44,702),(48,727),(50,743),(56,763)])), [])
   + [mir(BC,[(0,900),(8,888),(56.5,853),(40,834),(10,801.5),(7,803),(17.7,783),(0,762)])],
   [mir(BC,h,False) for h in ([(11.5,876),(47,852.5),(34,837),(11.5,813),(8,812),(7.5,826),(13,843),(15,854)],[(-11.5,876),(-47,852.5),(-34,837),(-11.5,813),(-8,812),(-7.5,826),(-13,843),(-15,854)])]
   + [mir(BC,[(0,798),(6,794),(9.8,785.5),(0,776)])])
YO_B = [(LO,HI),(-46+BC,HI),(-46+BC,900),(-97+BC,853.5),(-94+BC,848),(-60+BC,816),(-33+BC,790),(-35+BC,779.5),(-66+BC,810),(-88+BC,832),(-101+BC,843.5),(-112+BC,836),(-130,815),(-145,825.5),(-160,828),(-175,825),(-190,814.5),(-200,797),(-206,775),(LO,775),
        ]
YO_B2 = [(400,HI),(46+BC,HI),(46+BC,900),(97+BC,853.5),(94+BC,848),(60+BC,816),(33+BC,790),(35+BC,779.5),(66+BC,810),(88+BC,832),(104+BC,846.5),(120+BC,833),(127,827),(131,831.5),(140,838),(152,840.5),(165,840.5),(175,838.5),(184,832.5),(195,818),(210,790),(400,780)]
# shoulders: everything above the sculpted hem line
YOKE = {(27,0): ([YO_L, YO_R], []), (207,0): ([YO_B, YO_B2], []),
 (-40,0): ([[(LO,HI),(9,HI),(9,891.5),(6,888),(20,868),(200,868),(200,800),(8,857.5),(-2,858.5),(-4,858.5),(-8,864.5),(-14,866),(-22,865.5),(-32,863.5),(-42,859.5),(-58,850),(-70,838.5),(-85,822.5),(-97,807.5),(-111.7,787),(-118,801),(-124,816),(-132,842),(LO,900)]], []),
 (-90,0): ([[(LO,HI),(400,HI),(400,870),(90,861),(78,845),(66,826),(65,812),(61.3,786.5),(54,800),(45,813.5),(35,824.5),(26,833.5),(16,839),(8,841),(0,840),(-8,835),(-13,827),(-17,817),(LO,817)]], []),
 (90,0): ([[(400,HI),(11.5,HI),(11.5,851),(8,846),(-10,833),(-35,812),(-60,790),(-50,785),(-30,802),(0,828),(20,838.5),(34,843.2),(43,843),(49,848),(60,847.3),(75,844),(90,838.5),(101,831.5),(115,818),(128,804),(140,787.5),(400,786)]], []),
 (130,0): ([[(400,HI),(LO,HI),(LO,790),(-90,816),(-75,831),(-62,839.5),(-54,843),(-51,847.8),(-41,845),(-28,836),(-15,824),(1,807.5),(8,792),(18.7,764),(30,784),(40,801),(50,813.5),(58,824),(67,828),(73,825.5),(78,817),(400,817)]], []),
 }
TRAP_R = [(-135,60),(-38,60),(-38,42),(-15,46),(-15,5),(-38,-4),(-49,-18),(-58,-26),(-70,-26),(-90,-14),(-135,-8)]      # plan view (27, 89)
TRAP_L = [(40,650),(40,598),(46,583),(48,574),(54,592),(53.6,584),(54.2,574),(55.4,566),(100,566),(130,590),(130,650)]      # view (60, 45): the blue channel ends in one point, below the ledge
TRAP_R2 = [(-95,640),(-4,640),(3,609),(12,598.5),(17,588),(20.5,574),(-95,574)]      # view (-40, 45): the same point on the other side
TRAP_B = [[(-60,80),(-39,80),(-34,63),(-29,80),(-24,80),(-15,40),(-60,40)],[(38,80),(44.5,80),(49,63),(53.5,80),(75,80),(75,40),(38,40)]]      # plan view: back channels end in a point behind the collar
CROWN = (np.arange(0, 181, 5), [41.28, 41.14, 41.23, 41.54, 42.1, 42.75, 43.67, 44.84, 46.11, 46.97, 47.57, 48.07, 48.18, 47.66, 46.26, 44.91, 44.02, 43.44, 43.22, 43.31, 43.67, 44.37, 45.35, 46.64, 48.0, 48.81, 48.93, 48.51, 47.91, 47.11, 46.16, 45.09, 43.84, 42.83, 42.15, 41.72, 41.53])      # skull outline seen from the front: radius per angle about (6.5, 1010)
COLLAR = {(207,30): ([[(-57,785.5),(-45,783.5),(-30,782),(-15,781.5),(5,782),(20,784.5),(31,787.5),(31,HI),(-60,HI)]], []),
 (-90,20): ([[(-64,881),(-50,871),(-30,861.5),(-12,852),(3,843),(20,833),(22,832),(60,832),(60,HI),(-64,HI)]], []),
 (150,20): ([[(-37,820),(-30,828),(-20,839),(0,849),(20,856.5),(40,866),(50.5,873.5),(50.5,HI),(LO,HI),(LO,820)]], []),
 (-40,45): ([[(12,611),(0,619.5),(-15,629.5),(-35,640.5),(-48,650.5),(-52.5,662),(-50,680),(-45,692),(-45,HI),(300,HI),(300,606)]], []),
 (90,45): ([[(19,591),(28,606.5),(40,621.5),(57,639.5),(63.5,652),(62,665),(50,690),(50,HI),(LO,HI),(LO,590)]], [])}
NECK = {(-40,45): ([[(11,612),(8,619),(0,630.5),(-20,647),(-38,662),(-44.5,680),(-40,692),(-32,702),(-32,HI),(300,HI),(300,600),(14,606)]], []),
 (90,45): ([[(15,591.5),(17,605),(20,617.5),(35,631),(50,650),(56,663),(52,675),(37,690),(37,HI),(LO,HI),(LO,590)]], []),
 (207,30): ([[(-51.5,799.5),(-35,797),(-15,796.5),(5,797.5),(25,799.5),(25,HI),(-51.5,HI)]], []),
 (-90,20): ([[(-57,894),(-40,884),(-25,877),(-8,869),(5,859),(17,847.5),(21.5,836),(22,832),(60,832),(60,HI),(-57,HI)]], []),
 (150,20): ([[(-34,820.5),(-31,838),(-29,846),(-22,855.5),(-12,862.5),(10,870.5),(28,877),(42,885.5),(42,HI),(LO,HI),(LO,820)]], [])}
CHEST = ([BARS_L, BARS_R, BODY, LEG_IL, LEG_OL, LEG_IR, LEG_OR, M], BODY_H)
RIBS_L = [[(-5,751),(-2.2,757.5),(12,763),(36,771.5),(36,765.5),(15,757.5)],[(-9.8,740.7),(-6,747),(10,752.5),(35,761.5),(33,755),(10,746.5)],[(-15,730),(-11,736.5),(8,742),(32,750.5),(30.5,744.5),(8,735.5)]]
RIBS_R = [[(22.3,759.6),(20,765.5),(1,772),(-19,779),(-19,772.5),(3,764.8)],[(26,749),(22,755.8),(5,761),(-19,769.5),(-19,763),(3,754.8)],[(30,737.8),(27,744.2),(8,750.5),(-17,759.5),(-17,753),(5,745)]]
RIBS = {(-63,0): (RIBS_R, []), (117,0): (RIBS_L, [])}
# ---------------------------------------------------------------- forearms
BLADE_R = [[(LO,HI),(-226,HI),(-226,690),(-213,668),(-212.5,652),(-208,640),(-205,632),(-215,630),(-215,620),(-183,612),(-181,607),(-169,587.5),(-172,560),(LO,560)]]
STRAP_R = {(-20,0): ([[(-216,664),(-207,667.2),(-198,668),(-186,666),(-170,659.3),(-155,650.7),(-145,643.8),(-135.5,637.7),(-133,622.5),(-150,627.5),(-170,637.5),(-182,643),(-190,644.3),(-196,643),(-200,639),(-199,632),(-216,632)],
     [(-182,617.5),(-165,615),(-148,611),(-130,606.8),(-122.5,603.5),(-118,596),(-113,584),(-130,588.3),(-147,591.7),(-164,592),(-169,586),(-190,586),(-190,612)]], []),
  (-80,0): ([[(20,663.5),(30,666),(45,668),(60,666),(72,661.5),(84,653.5),(91,645),(95.5,634),(98.3,623),(96.5,622.5),(88,630),(78,637.8),(66,643.3),(56,643),(44,638),(26,631.3),(20,633)],
     [(63,617.5),(76,615.5),(90,612),(101,607.5),(106,602.5),(109,597),(114,584),(105,589),(95,592.3),(80,592.7),(70,586),(50,586),(50,612)]], []),
  (40,0): ([[(-270,669),(-250,668),(-245,658),(-237,647.5),(-228.7,639),(-228.5,628),(-230,622.3),(-240,628.5),(-250,634.5),(-270,640)],
     [(-248,616),(-241,612),(-230,606.5),(-230,583),(-237,587),(-247,591.7),(-270,591),(-270,616)]], [])}
BLADE_L = [[(400,HI),(202,HI),(202,676),(191,661),(187,652),(187,640),(184.5,632),(184,626),(195,620),(195,608),(156,602),(151,596),(141.5,580),(138.5,576.5),(150,560),(400,560)]]
STRAP_L = {(90,0): ([[(190,649),(175,649.7),(160,647.7),(148,643.7),(138,639),(124,631.5),(108,624),(105.3,609.3),(118,612.5),(135,616.5),(150,620.5),(163,624.3),(171,623.8),(176,615),(190,615)],
     [(158,602.5),(140,599),(120,594.5),(97.3,586.8),(100,580.5),(106,571),(120,577),(138,587.7),(141,577),(158,577)]], []),
  (150,0): ([[(-60,649),(-78,649.5),(-92,645.5),(-105,639),(-117,630),(-123,622),(-126,610),(-124,609.3),(-110,616),(-98,621),(-85,625),(-75,623),(-60,615)],
     [(-85,602.5),(-95,603),(-110,598.7),(-125,593.5),(-137,587),(-138,577),(-141.5,571),(-130,578),(-120,587),(-118.5,575.5),(-105,577),(-85,577)]], []),
  (30,0): ([[(270,651),(252,649),(247,641),(239,632),(231,627),(229.3,621),(230.5,610),(233,609),(243,614),(258,627.5),(270,628)],
     [(262,602.5),(249,601.5),(244,597),(233.5,586.7),(240,581),(247,572),(257.5,587),(262,577)]], [])}
PLATE = {(90,0): ([[(96.5,587),(100,580.5),(106,571),(120,577),(138,587.7),(136.5,575),(131.5,560),(128,551.5),(133.5,558),(150,556),(150,500),(84,500),(83.5,522),(92.3,549.5),(92.5,560),(90.5,563),(88,576),(91,583)]], []),
  (30,0): ([[(234,587),(240,581),(247.5,571.5),(257.5,587.3),(290,587),(290,500),(231,500),(231,523),(242.3,549.5),(240,560),(233.5,573),(230.5,580),(231,585)]], []),
  (150,0): ([[(-137.5,587),(-138,577),(-141.5,571.2),(-130,578.5),(-119.7,587.3),(-118.7,570),(-117.5,552.3),(-106,555.5),(-97.5,558),(-98,553),(-112,544),(-122,540),(-128,534),(-135,528),(-150,520),(-170,520),(-170,587)]], []),
  (-150,0): ([[(-300,580),(-257,578.5),(-254,570),(-245.5,552.5),(-232,557.5),(-229,554.5),(-228.5,550),(-233,545),(-240,540),(-250,520),(-300,500)]], [])}
# ---------------------------------------------------------------- hands
HAND_R = {(-10,0): ([
   [(-75,524),(-84,536),(-98,541.5),(-110,544),(-118,548.7),(-124,551),(-127.5,549.5),(-130,540),(-132.3,533),(-140,533),(-147,537.5),(-150.5,531),(-156,520),(-156,505),(-146,505),(-143.7,522.8),(-135,522.3),(-127,520.5),(-122.5,534),(-119,537),(-105,535.7),(-93,532.5),(-82,526)],
   [(-105,522.5),(-90,519),(-85,506.3),(-98.5,509.7)], [(-118.5,511.8),(-108,505),(-107,500),(-108,490),(-117.5,498)],
   [(-130,501.3),(-123.5,493),(-127.5,480),(-132.6,491.5)], [(-141,501.3),(-138,490),(-144,480),(-146.3,491)]], []),
  (-55,0): ([
   [(68,536.5),(56,541.5),(48.5,547.5),(44,550.3),(40,551),(38.2,549),(38.8,540),(37.8,533),(31,532.7),(22.5,537.2),(18,533),(17.3,521),(14.5,509),(21,507),(25,515),(28,522.7),(35,522.5),(44.5,520.7),(46.5,535),(49,537.5),(58,535.5),(72,531),(78,521),(84,525)],
   [(63,522.7),(76,519.7),(86,506),(71.5,510)], [(54,511.5),(68,504),(71.7,490.3),(56,498)], [(41.3,502.3),(49.5,494),(49.2,480.5),(39.3,490)], [(27.2,501.5),(30.3,490),(24,479.5),(19.7,492)]], []),
  (0,60): ([], [])}
THUMB_R = {(30,0): ([[(-181,561.8),(-172,566),(-165,569.5),(-150,561.3),(-168,559.5)]], []), (-55,0): ([[(43.5,561.5),(50,565.5),(57,570),(63.5,562.5),(61,559.8),(50,560)]], [])}
HAND_L = {(70,0): ([[(110,523),(127,530),(134,536),(140.7,535),(141,516),(151,517.3),(160,520),(160,507),(144,507),(133,506),(134.5,519),(131.5,523),(120,522.7),(108,517)],
     [(88,508),(103,498.5),(111,511.5),(104,515)],[(103,489),(113,489),(120.5,501),(112,499.5)],[(122,482.5),(129,495),(133,492),(128,480)]], []),
  (40,20): ([[(178,452),(183,456),(195,455),(205,459),(209,471),(214,472.5),(219,470),(219,441),(212,441),(213,457),(207,451),(196,448),(186,449),(183,444),(182,440),(170,441)]], []),
  (100,0): ([[(-10,520),(14,530),(22,536),(30,535),(30.3,515.5),(44.5,517.3),(46,511),(41,500),(38,496),(35,506.5),(20.5,505.5),(20.8,519),(17,523),(8,522.5),(-10,513)],[(-12,489),(-6.5,490.5),(3,505.5),(-3,502)],[(4,484),(13,500),(17,496),(11,481.5)]], [])}
# ---------------------------------------------------------------- shins
SHIN_R = {(-20,0): ([[(-93.5,299.5),(-100,281),(-102.3,262),(-101,245),(-98,228),(-92.5,211),(-86,195.5),(-83.5,194.3),(-67,205.7),(-55,219),(-45,238),(-38,262),(-38,277),(-46.5,252),(-58,234),(-68,219.5),(-79,209.5),(-84,218),(-88,232),(-89.7,250),(-87.5,273),(-83,291),(-86,299)]], []),
  (-80,0): ([[(30.5,299.5),(29.5,280),(33,260),(38.5,235),(44,212),(51,194),(56,196),(55.5,212),(50.3,235),(46.7,250),(43.2,270),(42,291),(38,299)]], []),
  (40,0): ([[(-137,200),(-134.5,194.2),(-116,206),(-100,226),(-84,249.5),(-75,265),(-74.5,281),(-83.5,273.5),(-91,260),(-103,240.5),(-117,222),(-131,209),(-136,221),(-139,240),(-136.5,260),(-131,280),(-137,285),(-145,250)]], [])}
SHIN_L = {(30,0): ([[(85,272),(98,273.7),(107,256),(119,237.5),(130,222),(140.7,213.3),(143.5,220),(146.5,235),(146.3,252),(144,275),(141,293),(147,295),(152,260),(150.5,222),(147.5,203),(144,196.2),(136,200.5),(124,209),(110,226),(100,241),(88,262)]], []),
  (90,0): ([[(7,273),(12,264),(18,240),(25,222.5),(34.7,213.3),(39.5,222),(44,238),(47,258),(48,280),(48,292),(60.5,295.8),(62.3,289),(62.2,268),(60.3,251),(56.3,232),(50,214.5),(44,202.5),(38.7,196.5),(28,203.5),(19,215.5),(13,230),(8.5,250),(5,273)]], []),
  (150,0): ([[(-91.5,292),(-78,296),(-77.5,290),(-85,264),(-91,243),(-97.5,222),(-103,205),(-106,196.5),(-112,200),(-110,225),(-104.5,225),(-102,245),(-98,267),(-94,285)]], [])}
S = types.SimpleNamespace(**{k: v for k, v in globals().items() if k[0] != "_"})

# ---------------------------------------------------------------- geometry
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)
def frame(yaw, el=0):
    a, e = np.radians(yaw), np.radians(el); w = np.array([np.sin(a)*np.cos(e), np.sin(e), np.cos(a)*np.cos(e)]); u = np.array([np.cos(a), 0, -np.sin(a)])
    return u, np.cross(w, u), w
def sdf_poly(x, y, poly):
    p = np.asarray(poly, float); q = np.roll(p, -1, 0); best = np.full(x.shape, 1e9, np.float32); ins = np.zeros(x.shape, bool)
    for (ax, ay), (bx, by) in zip(p, q):
        ex, ey = bx-ax, by-ay; wx, wy = x-ax, y-ay; t = np.clip((wx*ex+wy*ey)/max(ex*ex+ey*ey, 1e-9), 0, 1)
        best = np.minimum(best, (wx-t*ex)**2 + (wy-t*ey)**2)
        c = (ay > y) != (by > y); ins ^= c & (x < ex*(y-ay)/(by-ay if by != ay else 1e-9)+ax)
    d = np.sqrt(best); return np.where(ins, -d, d)
def sdf_set(x, y, spec):
    A, H = spec; d = np.full(x.shape, 1e3, np.float32)
    for p in A: d = np.minimum(d, sdf_poly(x, y, p))
    if H:
        h = np.full(x.shape, 1e3, np.float32)
        for p in H: h = np.minimum(h, sdf_poly(x, y, p))
        d = np.maximum(d, -h)
    return d
def sdf_views(P, N, spec, pw=3, lo=.12):
    """P in mm. Blend of per-view signed distances, weighted by how squarely the surface faces each view."""
    num = np.zeros(len(P), np.float32); den = np.full(len(P), 1e-9, np.float32)
    for (yaw, el), s in spec.items():
        if not s[0]: continue
        u, v, w = frame(yaw, el); k = np.clip(N@w-lo, 0, None)**pw; m = k > 0
        d = sdf_set((P@u)[m], (P@v)[m], s) if m.any() else 0
        num[m] += k[m]*d; den[m] += k[m]
    return np.where(den > 1e-6, num/den, 50.)
def chest_spec():
    A, H = S.CHEST; return {(27, 0): (A, H)}
def chest_sdf(P, N, bars=True):
    u, v, w = frame(27); x, y = P@u, P@v; d = sdf_set(x, y, S.CHEST)
    if bars: d = np.minimum(d, np.minimum(sdf_poly(x, y, S.YO_L), sdf_poly(x, y, S.YO_R)))
    return np.where(N@w > .05, d, 50.)
smooth = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))
class Mesh:
    def __init__(s, U, F): s.P = U.astype(float)*1000; s.F = F; e = np.vstack([F[:, [0,1]], F[:, [1,2]], F[:, [2,0]]]); s.e = np.unique(np.sort(e, 1), axis=0); s.n = len(U)
    def normals(s):
        t = s.P[s.F]; fn = np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0]); n = np.zeros_like(s.P)
        for k in range(3): np.add.at(n, s.F[:,k], unit(fn)*1.0)
        return unit(n)
    def lap(s, keep=None):
        a, b = s.e.T; w = np.ones(len(a)) if keep is None else keep.astype(float)
        A = coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), (s.n, s.n)).tocsr(); d = np.asarray(A.sum(1)).ravel(); return diags(1/np.maximum(d, 1e-9))@A, d > 0
    def taubin(s, W, it, lam=.5, mu=-.53, keep=None):
        A, ok = s.lap(keep); W = (W*ok)[:, None]
        for i in range(it):
            for l in (lam, mu): s.P += l*W*(A@s.P-s.P)
    def heat(s, W, it, lam=.5, keep=None, normal=False):
        A, ok = s.lap(keep); W = (W*ok)[:, None]
        for i in range(it):
            D = A@s.P-s.P
            if normal: n = s.normals(); D = n*(D*n).sum(1, keepdims=True)
            s.P += lam*W*D
    def convex(s):
        A, _ = s.lap(); n = s.normals(); a, b = s.e.T; L = np.linalg.norm(s.P[a]-s.P[b], axis=1); m = np.zeros(s.n); c = np.zeros(s.n)
        for i, j in ((a, b), (b, a)): np.add.at(m, i, L); np.add.at(c, i, 1)
        return -((A@s.P-s.P)*n).sum(1)/(m/c)
    def sharp(s, deg):
        F = s.F; t = s.P[F]; fn = unit(np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0])); e = np.sort(np.vstack([F[:, [0,1]], F[:, [1,2]], F[:, [2,0]]]), 1); f = np.tile(np.arange(len(F)), 3)
        o = np.lexsort((e[:,1], e[:,0])); e, f = e[o], f[o]; bad = (fn[f[::2]]*fn[f[1::2]]).sum(1) < np.cos(np.radians(deg)); m = np.zeros(s.n, bool); m[e[::2][bad].ravel()] = 1; return m
def soften(m, fsdf, sel, frac=.8, inner=(14, 34), band=4., it=10, hmax=3.4):
    """The relief edges are too ragged for the vertex density: sink the raised panels by `frac` of their local height and iron the
    walls out; the crisp bevel is carried by the normal map, which follows the outline exactly."""
    P = m.P; n = m.normals(); A, _ = m.lap(); ns = n.copy()
    for _ in range(14): ns = A@ns
    ns = unit(ns); d = fsdf(P, n); top = np.nonzero(sel & (d < -.4) & (d > -3))[0]; gr = np.nonzero(sel & (d > .8) & (d < 4))[0]
    T = cKDTree(P[gr]); dd, j = T.query(P[top], k=4, distance_upper_bound=9); ok = np.isfinite(dd).all(1); t = top[ok]
    h = ((P[t][:, None]-P[gr[j[ok]]])*ns[t][:, None]).sum(2).mean(1); g = (h > .2) & (h < 5); t, h = t[g], np.clip(h[g], 0, hmax)
    dd, j = cKDTree(P[t]).query(P, k=min(12, len(t))); w = np.exp(-(dd/7.)**2)+1e-9; H = (w*h[j]).sum(1)/w.sum(1)
    k = sel*smooth(.5, -.6, d)*smooth(inner[1], inner[0], -d); m.P = P-ns*(H*frac*k)[:, None]
    W = sel*smooth(band, band*.5, np.abs(d)); m.heat(W, it, .5, None, True); m.heat(W, it//2); m.taubin(W, 4*it); m.heat(W, 2, .5, None, True); print("soften", len(t), "h", np.median(h).round(2))
RIMS = {-20: ([[(-342.5,877),(-357,855)],[(-357,855),(-355,820),(-345,773),(-329,725),(-310,680)],[(-294,655.5),(-250,646),(-214,638)],[(-214,665),(-245,673.5),(-271,682.5)],[(-342,877),(-330,822),(-310,762),(-290,716),(-274,684)]],
   [[(-295,633.5),(-257,628.5)],[(-255,627),(-239,612)],[(-236,611),(-207,609.5)],[(-294,632),(-272,611),(-251,594)],[(-243,590),(-207,589)]]),
 90: ([[(338.5,868),(353.5,845)],[(353.5,845),(340,787),(325,740),(307,700),(293,668)],[(279,650),(235,638.5),(193,629)],[(193,655.5),(225,664),(255,673)],[(338.5,868),(322,812),(300,758),(277,712),(258,677)]],
   [[(271,625),(232,619)],[(230,618),(213,603)],[(210,602.5),(191,601)],[(271,623),(245,601),(221,583)],[(218,582),(191,580.5)]])}
def blades(m, deg=30, squash=1.):
    """Every blade edge is one clean low-order curve: rim vertices are snapped onto a robust cubic / line fitted per edge and per side."""
    sh = m.sharp(deg); P0 = m.P.copy(); A, _ = m.lap()
    for a, two in RIMS.items():
        fu, fv, fw = frame(a); u, y = P0@fu, P0[:, 1]; far = (u < -205) if a < 0 else (u > 189)
        for lo, secs in enumerate(two):
            s = far & (P0[:, 1] > 575) & ((y > 628) if lo == 0 else (y < (636 if a < 0 else 628.5))); Q = P0[s]; w = np.ones(len(Q), bool)
            for _ in range(8): c = Q[w].mean(0); vt = np.linalg.svd(Q[w]-c, full_matrices=False)[2]; w = np.abs((Q-c)@vt[2]) < 6
            pn = vt[2]*np.sign(vt[2]@fw); t = (P0-c)@pn; s &= np.abs(t) < 10.5; done = 0
            for g in secs:
                g = np.array(g, float); e = unit(g[-1]-g[0]); q = np.array([-e[1], e[0]]); x = (np.c_[u, y]-g[0])@e; z = (np.c_[u, y]-g[0])@q; gx, gz = (g-g[0])@e, (g-g[0])@q; L = gx[-1]
                near = s & sh & (x > -.5) & (x < L+.5) & (np.abs(z-np.interp(x, gx, gz)) < 5.5); deg = 1 if len(g) == 2 else 3
                fits = []
                for cl in (t > 1.8, t <= 1.8):
                    I = np.nonzero(near & cl)[0]
                    if len(I) < 5: continue
                    k = np.ones(len(I), bool)
                    for thr in (3, 2, 1.2, .8, .8):
                        co = np.polyfit(x[I[k]]/L, z[I[k]], deg); r = z[I]-np.polyval(co, x[I]/L); k = np.abs(r-np.median(r[k])) < thr
                        if k.sum() < deg+3: k = np.abs(r) < 3; break
                    ct = np.polyfit(x[I[k]]/L, t[I[k]], min(deg, 2)); rt = np.clip(t[I]-np.polyval(ct, x[I]/L), -1.5, 1.5); h = np.abs(r) < 2.6; J = I[h]; done += len(J)
                    dz = -r[h]; m.P[J] = P0[J]+dz[:, None]*(q[0]*fu+q[1]*fv)-rt[h][:, None]*pn; fits.append((J, co, ct))
                if squash < 1 and len(fits) == 2:           # bring the two rims together: a keen edge, no stepped wall
                    for (J, co, ct), (_, c2, t2_) in (fits, fits[::-1]):
                        k = (1-squash)*.5*smooth(214 if a < 0 else 193, 226 if a < 0 else 205, np.abs(u[J])); X_ = x[J]/L
                        m.P[J] += (k*(np.polyval(c2, X_)-np.polyval(co, X_)))[:, None]*(q[0]*fu+q[1]*fv)+(k*np.clip(np.polyval(t2_, X_)-np.polyval(ct, X_), -8, 8))[:, None]*pn
                if squash < 1 and len(fits) == 2:           # nothing may stand proud of the finished edge
                    cm = lambda X_: .5*(np.polyval(fits[0][1], X_)+np.polyval(fits[1][1], X_)); tm = lambda X_: .5*(np.polyval(fits[0][2], X_)+np.polyval(fits[1][2], X_)); u1, y1 = m.P@fu, m.P[:, 1]
                    x1, z1 = (np.c_[u1, y1]-g[0])@e, (np.c_[u1, y1]-g[0])@q; I = np.nonzero(s & (x1 > -.5) & (x1 < L+.5) & (np.abs(z1-np.interp(x1, gx, gz)) < 6) & (np.abs(u1) > (226 if a < 0 else 205)))[0]; X_ = x1[I]/L
                    ins = np.sign(np.median((z1-np.interp(x1, gx, gz))[s & (x1 > 0) & (x1 < L) & (np.abs(z1-np.interp(x1, gx, gz)) < 25)])); dv = (z1[I]-cm(X_))*ins; k = dv < 1.7; J = I[k]; t1 = (m.P[J]-c)@pn
                    m.P[J] += ((.12*np.maximum(dv[k], 0)-dv[k])*ins)[:, None]*(q[0]*fu+q[1]*fv)+(-.7*(t1-tm(X_[k])))[:, None]*pn
            if squash < 1:
                cn = np.array([secs[0][0]]+([[-272,683]] if a < 0 else [[256.5,675]])*(lo == 0), float); dc = np.min(np.hypot(m.P@fu-cn[:, :1], m.P[:, 1]-cn[:, 1:]), axis=0); m.heat(s*smooth(4.5, 2, dc), 4)
            idx = np.nonzero(s & ~sh)[0]; t2 = (m.P-c)@pn; sd = t2 > 0; ea, eb = m.e.T; B, ok = m.lap(sd[ea] == sd[eb]); W = np.zeros(m.n); W[idx] = .5; W[~ok] = 0; t0 = t2.copy()
            for _ in range(12): t2 = t2+W*np.clip(B@t2-t2, -1, 1)
            m.P[idx] += np.clip((t2-t0)[idx], -1.2, 1.2)[:, None]*pn; print("blade", a, lo, "rim", int((s & sh).sum()), "snapped", done, "move", np.linalg.norm(m.P-P0, axis=1).max().round(2))
def unfold(m, sel, it=60, dot=.72):
    """Relax slivers / folded triangles that still disagree with the broad surface direction."""
    A, _ = m.lap(); hit = 0
    for i in range(it):
        ns = m.normals()
        for _ in range(8): ns = A@ns
        ns = unit(ns); t = m.P[m.F]; fn = unit(np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0])); bad = ((fn*ns[m.F].mean(1)).sum(1) < dot) & sel[m.F].all(1)
        if not bad.any(): break
        W = np.zeros(m.n); W[m.F[bad].ravel()] = 1; W = np.maximum(W, .6*((A@W) > 0))*sel; m.P += .6*W[:, None]*(A@m.P-m.P); hit = max(hit, bad.sum())
    print("unfold", hit, "->", int(bad.sum()))
def fair(m, d, sel, lo=-7., hi=4., soft=.02, reach=9., quiet=False):
    """Thin-plate refit across a panel edge: the ragged wall is dropped and the surface re-spanned from the cloth on either side."""
    from scipy.sparse.linalg import spsolve
    A, _ = m.lap(); I = diags(np.ones(m.n)); L = (I-A).tocsr(); fr = sel & (d < reach) & (d > lo-5); ring = (A@((A@fr.astype(float)) > 0).astype(float)) > 0; ring |= fr
    w = np.where(fr, 2e-4+soft*np.maximum(smooth(1.6, hi, d), smooth(-3.5, lo, d)), 0.); f = np.nonzero(fr)[0]; k = np.nonzero(~fr)[0]; R = np.nonzero(ring)[0]
    Lf, Lk = L[R][:, f], L[R][:, k]; M = (Lf.T@Lf+diags(w[f])).tocsc(); rhs = -(Lf.T@(Lk@m.P[k]))+w[f][:, None]*m.P[f]; P0 = m.P[f].copy()
    m.P[f] = np.column_stack([spsolve(M, rhs[:, c]) for c in range(3)])
    if not quiet: print("fair", len(f), "max", np.linalg.norm(m.P[f]-P0, axis=1).max().round(2))
def mend(m, sel, dot=.86, it=6, grow=1):
    """Find leftover nicks (faces that disagree with the broad surface) and re-span just those spots."""
    A, _ = m.lap(); n0 = None
    for i in range(it):
        ns = m.normals()
        for _ in range(6): ns = A@ns
        ns = unit(ns); t = m.P[m.F]; fn = unit(np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0])); bad = ((fn*unit(ns[m.F].mean(1))).sum(1) < dot) & sel[m.F].all(1); n0 = bad.sum() if n0 is None else n0
        if not bad.any(): break
        W = np.zeros(m.n); W[m.F[bad].ravel()] = 1
        for _ in range(grow+i//2): W = ((A@W) > 0)*1.
        fair(m, np.where((W > 0) & sel, -1., 50.), np.ones(m.n, bool), soft=0., quiet=True)
    print("mend", n0, "->", bad.sum())
def slide_back(m, P0, sel, keep=.94):
    """Smoothing drags vertices along the surface and stretches the atlas; put them back over their original spot, on the new smooth surface."""
    A, _ = m.lap(); ns = m.normals()
    for _ in range(4): ns = A@ns
    ns = unit(ns); T = cKDTree(m.P); I = np.nonzero(sel)[0]; X = P0[I].copy()
    for _ in range(4):
        dd, j = T.query(X, k=14); w = np.exp(-(dd/np.maximum(dd[:, 6:7], .5))**2)*((ns[j]*ns[I][:, None]).sum(2) > .3)+1e-9; w /= w.sum(1, keepdims=True); c = (w[..., None]*m.P[j]).sum(1); q = unit((w[..., None]*ns[j]).sum(1)); X -= ((X-c)*q).sum(1, keepdims=True)*q
    d = np.linalg.norm(X-m.P[I], axis=1); ok = d < 16; m.P[I[ok]] += keep*(X[ok]-m.P[I[ok]]); print("slide", len(I), "mean", d.mean().round(2), "skipped", int((~ok).sum()))
def stretch(P, UV, F, Fu):
    """Texel stretch per face (max singular value of uv -> mm, relative to the median)."""
    t, q = P[F], UV[Fu]; e1, e2 = t[:,1]-t[:,0], t[:,2]-t[:,0]; a, b = q[:,1]-q[:,0], q[:,2]-q[:,0]; det = a[:,0]*b[:,1]-a[:,1]*b[:,0]; det = np.where(np.abs(det) < 1e-14, 1e-14, det)
    pu, pv = (e1*b[:,1:2]-e2*a[:,1:2])/det[:, None], (e2*a[:,:1]-e1*b[:,:1])/det[:, None]; E, G_, H = (pu*pu).sum(1), (pu*pv).sum(1), (pv*pv).sum(1); s_ = np.sqrt((E+H)/2+np.sqrt(((E-H)/2)**2+G_**2)); return s_/np.median(s_)
def flat_M(m):
    """The sculpted 'M' under the skull was a broken diagonal bar: sink it into the belly; a symmetric M is painted / normal-mapped instead."""
    u, v, w = frame(27); x, y, z = m.P@u, m.P@v, m.P@w; n = m.normals()
    zone = [(-6.5,721),(-10.3,729),(-10.8,741),(-11.6,752),(-3.5,764),(0,768),(2.5,771),(8,763.5),(19.5,750.3),(31,763.5),(37,770),(41,767),(50.5,755),(48.8,742),(43,727),(41.5,718),(30,711),(9,711)]
    d = sdf_poly(x, y, zone); f = (n@w > -.2) & (z > 0); gr = f & (d < 14) & (((y < 716) & (np.abs(x-19.5) < 24)) | (d < 0))
    X = lambda i: np.c_[np.ones(i.sum()), x[i]-19.5, y[i]-740, (x[i]-19.5)**2, (y[i]-740)**2]; use = gr.copy()
    for _ in range(12):
        co = np.linalg.lstsq(X(use), z[use], rcond=None)[0]; r = np.full(m.n, 9.); r[gr] = z[gr]-X(gr)@co; use = gr & (r < .3) & (r > -1.5)
    i = f & (d < .5); k = smooth(.5, -1.2, d[i]); m.P[i] += ((X(i)@co-z[i])*k)[:, None]*w; W = f*smooth(3, 0, d)
    m.taubin(W, 15); print("M base", use.sum(), r[use].std().round(2))
def crown(P, inv=False):
    """Round the skull cap: outline pulled from a flat-topped shape onto an ellipse (seen from the front)."""
    P = P.copy(); q = np.nonzero((P[:, 1] > 1010) & (np.abs(P[:, 0]-6.5) < 60))[0]; dx, dy = P[q, 0]-6.5, P[q, 1]-1010; th = np.degrees(np.arctan2(dy, dx))
    th = np.clip(th, 0, 180); k = PchipInterpolator(*S.CROWN)(th); a = np.where(th < 90, S.CROWN[1][0], S.CROWN[1][-1]); T = np.radians(th); e = 1/np.sqrt((np.cos(T)/a)**2+(np.sin(T)/44.)**2)
    f = 1+.6*(e/k-1)*smooth(0, 14, dy*(1 if not inv else 1.04)); f = 1/f if inv else f; P[q, 0] = 6.5+dx*f; P[q, 1] = 1010+dy*f
    return P
def blade_corner(m):
    """Lower heel of the big left blade: the inner chamfer ring joins the outer edge, so no slanted facets face the viewer."""
    a, b, c = frame(90); x, y = m.P@a, m.P[:, 1]; s = np.nonzero((x > 276) & (x < 296) & (y > 643) & (y < 677))[0]; Q = np.c_[x[s], y[s]]; h = np.array([(296.5,678.5),(293,671),(289.5,663.5),(285.8,656.5),(281.8,650.3),(277.5,646.2)])
    ln = np.concatenate([np.linspace(p, q, 40) for p, q in zip(h, h[1:])]); d, i = cKDTree(ln).query(Q); k = d < 6.5
    ct = ln.mean(0)-[14., -9.]; tgt = ln[i[k]]; tgt = tgt-.25*unit(tgt-ct); dv = (tgt-Q[k])*smooth(6.5, 5.5, d[k])[:, None]; m.P[s[k]] += dv[:, :1]*a+dv[:, 1:]*b
def refine_geometry(U, F):
    m = Mesh(U, F); P0 = m.P.copy(); n = m.normals(); P = m.P
    bu, _, bw = frame(27); tu, tw = P@bu-14, P@bw; X, Y, Z = P.T
    dch = chest_sdf(P, n); drib = sdf_views(P, n, S.RIBS); 
    dsh = np.minimum(np.where(X < -20, sdf_views(P, n, S.SHIN_R), 50), np.where(X > 20, sdf_views(P, n, S.SHIN_L), 50))
    torso = np.abs(tu) < 118
    # broad cleanup: spine crease, love-handle ripples, knees, cap ridge on the crown
    wsp = smooth(26, 6, np.abs(P@frame(207)[0]+8))*(n@frame(207)[2] > .2)*smooth(600, 630, Y)*smooth(935, 915, Y)
    m.heat(wsp, 60)
    ww = smooth(585, 625, Y)*smooth(738, 715, Y)*smooth(48, 66, np.abs(tu))*torso*(np.minimum(dch, drib) > 4)*(np.abs(tu) < 112)
    m.taubin(ww, 60); m.heat(ww*.5, 14)
    wk = smooth(238, 262, Y)*smooth(375, 340, Y)*smooth(2., 7., dsh); m.taubin(wk, 40); m.heat(wk*.5, 8)
    dh = sdf_views(P, n, S.HEAD); wh = smooth(1002, 1012, Y)*smooth(2, 5, dh); m.taubin(wh, 60); m.heat(wh, 6)
    blades(m); blades(m, 18, .3); flat_M(m)
    soften(m, chest_sdf, torso & (P0@bw > 0) & (n@bw > -.1) & (tu > -118) & (Y < 893), .95, it=14, band=6.)
    soften(m, lambda p, q: sdf_views(p, q, S.HEAD), (Y > 908) & (np.hypot(X-10, Z-25) < 75), .92, it=9, band=4.5)
    soften(m, lambda p, q: sdf_views(p, q, S.SHIN_R), (X < -20) & (Y < 312) & (Y > 180), .75)
    soften(m, lambda p, q: sdf_views(p, q, S.SHIN_L), (X > 20) & (Y < 312) & (Y > 180), .75)
    armR = (X < -115) & (Y > 570) & (Y < 690); armL = (X > 115) & (Y > 582) & (Y < 690)
    soften(m, lambda p, q: sdf_views(p, q, S.STRAP_R), armR & (P0@frame(-20)[0] > -204), .55, it=8, band=3.)
    soften(m, lambda p, q: sdf_views(p, q, S.STRAP_L), armL & (P0@frame(90)[0] < 180), .55, it=8, band=3.)
    fr = (P0@bw > 0) & (n@bw > .1) & torso & (Y > 615) & (Y < 886); dc = chest_sdf(P0, n); unfold(m, fr & (np.abs(dc) < 8), 120, .93)
    unfold(m, (Y > 908) & (np.hypot(X-10, Z-25) < 75) & (np.abs(dh) < 6), 120, .9); unfold(m, (Y < 312) & (Y > 175) & (np.abs(dsh) < 7), 120, .93)
    # ragged leg / forearm seams and the shoulder-panel ledge
    A, _ = m.lap(); sh = m.sharp(26).astype(float)
    for _ in range(2): sh = np.maximum(sh, ((A@sh) > .1)*.8)
    leg = (Y < 600)*smooth(84, 92, Y)*(np.abs(X) < 150)*(~((X < -95) & (Y > 420))); wl = sh*leg; m.heat(wl, 12); m.taubin(wl, 30)
    unfold(m, leg*(np.abs(X) < 150) > .5, 60, .9); bk = (P0@frame(207)[2] > 5)*(np.abs(P@frame(207)[0]) < 95)*(Y > 560)*(Y < 760); m.heat(sh*bk, 12); unfold(m, bk > 0, 40, .9)
    df = np.minimum(sdf_views(P0, n, S.STRAP_R), 60)*(X < 0)+np.minimum(sdf_views(P0, n, S.STRAP_L), 60)*(X > 0)
    arm = (np.abs(X) > 100)*(Y > 600)*(Y < 695)*smooth(2, 5, df)*(P0@frame(-20)[0] > -214)*(P0@frame(90)[0] < 190); m.heat(sh*arm, 10); m.taubin(sh*arm, 15)
    # hem of the shoulder panels, hand plates: iron only
    dy = sdf_views(P0, n, S.YOKE); nb = (X > -225)*(Z > -190); wy = nb*(Y > 755)*(Y < 880)*(np.abs(tu) > 100)*smooth(5, 2, np.abs(dy)); m.heat(wy, 8, .5, None, True)
    dl = nb*(Y > 790)*(Y < 905)*(np.abs(tu) > 85)*smooth(3, 7, np.abs(dy))*sh; m.heat(dl, 14); m.taubin(dl, 10)
    dq = sdf_views(P0, n, S.HAND_R); wq = (X < -90)*(Y < 556)*(Y > 470)*smooth(4, 1.5, np.abs(dq)); m.heat(wq, 4, .5, None, True)
    n0 = Mesh(U, F).normals()
    for _ in range(10): n0 = A@n0
    n0 = unit(n0); dh, dsh, drib, dy = sdf_views(P0, n0, S.HEAD), np.where(X < 0, sdf_views(P0, n0, S.SHIN_R), sdf_views(P0, n0, S.SHIN_L)), sdf_views(P0, n0, S.RIBS), sdf_views(P0, n0, S.YOKE)
    ck = chest_sdf(P0, n0); fair(m, ck, (P0@bw > 0) & (np.abs(tu) < 122) & (Y > 610) & (Y < 893))
    fair(m, dh, (Y > 908) & (np.hypot(X-10, Z-25) < 75)); fair(m, dsh, (Y < 315) & (Y > 178))
    fair(m, drib, (Y > 720) & (Y < 792) & (np.abs(X) < 113) & (np.abs(tu) < 116), soft=.01)
    fair(m, dy, nb & (Y > 755) & (Y < 880) & (np.abs(tu) > 95), reach=6.)
    ds = np.where(X < 0, sdf_views(P0, n0, S.STRAP_R), sdf_views(P0, n0, S.STRAP_L)); fair(m, ds, (armR & (P0@frame(-20)[0] > -204)) | (armL & (P0@frame(90)[0] < 180)), soft=.05, reach=5.)
    tors = (P0@bw > 0) & (np.abs(tu) < 100) & (Y > 612) & (Y < 886); face = (Y > 940) & (np.hypot(X-10, Z-25) < 75) | ((Y > 905) & (Z > 52)); shd = nb & (np.abs(tu) > 95) & (Y > 785) & (Y < 885); legs = (Y > 95) & (Y < 540) & (np.abs(X) < 150) & ~((X < -95) & (Y > 420))
    mend(m, tors | face | shd)
    zone = np.minimum.reduce([np.where((P0@bw > 0) & (np.abs(tu) < 122) & (Y > 600) & (Y < 893), ck, 50), np.where(Y > 905, dh, 50), np.where((Y < 318) & (Y > 170), dsh, 50), np.where((Y > 715) & (Y < 795) & (np.abs(X) < 116), drib, 50), np.where(nb & (Y > 750) & (Y < 885) & (np.abs(tu) > 90), dy, 50)])
    slide_back(m, P0, zone < 10.5); mz = smooth(36, 28, np.hypot(P0@bu-19.5, (P0[:, 1]-742)))*(P0@bw > 0); m.heat(mz, 14, .5, None, True); m.taubin(mz, 6)
    m.heat((zone < 9)*.7, 3, .5, None, True); unfold(m, zone < 9, 60, .45)
    nick = np.hypot(P0[:, 0]+177, P0[:, 1]-518) < 8; nick &= P0[:, 2] > P0[nick, 2].max()-14; m.heat(nick*1., 12)
    # upper-arm fold: soften the hard crease
    a, b, c = frame(90); n1 = m.normals(); dl = np.full(m.n, 99.); x, y = m.P@a, m.P[:, 1]
    for (x0, y0), (x1, y1) in (((138,795),(153,764)),((153,764),(159,784))):
        ex, ey = x1-x0, y1-y0; t = np.clip(((x-x0)*ex+(y-y0)*ey)/(ex*ex+ey*ey), 0, 1); dl = np.minimum(dl, np.hypot(x-x0-t*ex, y-y0-t*ey))
    wc = smooth(13, 4, dl)*(m.P[:, 0] > 60)*(n1@c > .1); m.heat(wc, 80); m.taubin(wc, 10)
    blade_corner(m); m.P = crown(m.P)
    print("move max/mean", np.linalg.norm(m.P-P0, axis=1).max().round(2), np.linalg.norm(m.P-P0, axis=1).mean().round(3))
    Q = (m.P/1000).astype(np.float32)
    for _ in range(5):                                     # never let two vertices land on the same spot
        _, i, c = np.unique(Q, axis=0, return_inverse=True, return_counts=True); bad = c[i.reshape(-1)] > 1
        if not bad.any(): break
        print("dups", bad.sum(), m.P[bad].round(1).tolist()[:4]); Q[bad] = (.5*Q[bad] + .5*P0[bad]/1000).astype(np.float32); m.P[bad] = Q[bad]*1000
    return Q

LEDGE = {(60, 45): [[(98,592),(124,601)],[(108,590),(128,570),(150,557)]], (-40, 45): [[(-54,579),(-22,586)],[(-35,582),(-37,550),(-44,535),(-60,517),(-80,504)]]}
def ledge_normals(P, N):
    """The shoulder shell dives through the chest shell beside the trapezius; shade across that junction as one surface."""
    for vw, ls in LEDGE.items():
        a, b, c = frame(*vw); q = (N@c > .15) & (P[:, 1] > 825) & (P[:, 1] < 930); x, y = P@a, P@b; d = np.full(len(P), 99.)
        for l in ls:
            for (x0, y0), (x1, y1) in zip(l, l[1:]): ex, ey = x1-x0, y1-y0; t = np.clip(((x-x0)*ex+(y-y0)*ey)/(ex*ex+ey*ey), 0, 1); d = np.where(q, np.minimum(d, np.hypot(x-x0-t*ex, y-y0-t*ey)), d)
        near = P[q & (d < 3)]; dd, _ = cKDTree(near).query(P); I = np.nonzero(dd < 16)[0]; J = np.nonzero((dd < 32) & (N@c > .15))[0]; D = ((P[I][:, None]-P[J][None])**2).sum(2); w = np.exp(-D/(2*7.**2))*smooth(1.5, 7, d[J])[None]+1e-12
        S_ = unit(w@N[J]); k = smooth(16, 8, dd[I])[:, None]; N[I] = unit(N[I]*(1-k)+S_*k)
    return N
def blade_normals(P, F, fn, N):
    """Left blades: each broad side shades as one flat plate, the turn happens only on the hairline rim."""
    x, y = P@frame(90)[0], P[:, 1]; far = (x > 200) & (P[:, 2] < -186)
    for s in (far & (y > 630), far & (y <= 630) & (y > 575)):
        c = P[s].mean(0); pn = np.linalg.svd(P[s]-c, full_matrices=False)[2][2]; pn = pn*np.sign(pn@frame(90)[2]); f = s[F].all(1); k = fn[f]@pn; a = np.zeros(len(P))
        for j in range(3): np.add.at(a, F[f, j], k)
        w = smooth(200, 212, x[s])[:, None]; N[s] = unit(N[s]*(1-w)+np.where(a[s] >= 0, 1., -1.)[:, None]*pn*w)
    return N
def smooth_normals(g):
    """Area-weighted vertex normals (hairline slivers along stitched seams get no say), relaxed over the cloth areas."""
    F = g.weld[g.F]; P = g.U*1000; t = P[F]; fn = np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0]); n = np.zeros(P.shape)
    for k in range(3): np.add.at(n, F[:, k], fn)
    m = Mesh(g.U, F); A, _ = m.lap(); a = np.linalg.norm(n, axis=1, keepdims=True); X, Y, Z = P.T; u20, u90 = P@frame(-20)[0], P@frame(90)[0]
    leg = smooth(88, 100, Y)*((Y < 600) & (np.abs(X) < 150) & ~((X < -88) & (Y > 425))); tor = ((Y >= 600) & (Y < 884) & (u20 > -205) & (u90 < 182))*1.; head = smooth(925, 940, Y)*(np.hypot(X-10, Z-25) < 75)
    strap = np.minimum(np.where(X < 0, sdf_views(P, m.normals(), S.STRAP_R), 50), np.where(X > 0, sdf_views(P, m.normals(), S.STRAP_L), 50)); W = np.maximum.reduce([leg, tor, head])*smooth(1, 3, strap); q = n.copy(); w = a+.05*np.median(a)
    for it in range(7): q = A@q*.5+q*.5
    q = unit(n)*(1-W[:, None])+unit(q)*W[:, None]; ok = np.linalg.norm(q, axis=1) > .1; ang = m.normals(); q[~ok] = ang[~ok]; q = blade_normals(P, F, fn, ledge_normals(P, unit(q))); g.N = q[g.weld].astype(np.float32); g.tangents()

# ---------------------------------------------------------------- maps
C = lambda h: np.array([int(h[i:i+2], 16) for i in (1, 3, 5)], np.float32)
def circuit(seed=7, mm=256, k=10):
    """Printed-circuit sheet (mm x mm millimetres at k px/mm): bus runs with 45 degree jogs, chips, pads and tick text, in patches."""
    R = np.random.default_rng(seed); n = mm*k; im = Image.new("L", (n, n)); d = ImageDraw.Draw(im); w = max(2, round(.42*k)); J = lambda *a: [tuple(v*k for v in p) for p in a]
    def run(x, y, ax, L, m, gap, v):
        pts = [(x, y)]; t = 0
        while t < L:
            s = R.uniform(6, 20); pts.append((pts[-1][0]+(s if ax else 0), pts[-1][1]+(0 if ax else s))); t += s
            if t < L: j = R.choice([-1, 1])*R.uniform(2, 6); pts.append((pts[-1][0]+(abs(j) if ax else j), pts[-1][1]+(j if ax else abs(j)))); t += abs(j)
        for i in range(m):
            q = [(px+(0 if ax else i*gap), py+(i*gap if ax else 0)) for px, py in pts]
            if R.random() < .45:                          # dashed trace
                for a, b in zip(q, q[1:]):
                    l = np.hypot(b[0]-a[0], b[1]-a[1]); s = 0
                    while s < l:
                        e = min(l, s+R.uniform(.8, 3.5)); f = lambda r: (a[0]+(b[0]-a[0])*r/l, a[1]+(b[1]-a[1])*r/l); d.line(J(f(s), f(e)), fill=v, width=w); s = e+R.uniform(.5, 1.1)
            else: d.line(J(*q), fill=v, width=w, joint="curve")
            for px, py in (q[0], q[-1]): r = .75; d.ellipse([(px-r)*k, (py-r)*k, (px+r)*k, (py+r)*k], outline=v, width=w)
    for _ in range(170): run(R.uniform(-10, mm), R.uniform(-10, mm), R.random() < .3, R.uniform(18, 60), R.integers(1, 5), R.uniform(1.6, 2.4), int(R.uniform(120, 255)))
    for _ in range(90):                                    # chips with pins
        x, y, a, b = R.uniform(0, mm), R.uniform(0, mm), R.uniform(4, 11), R.uniform(3, 8); v = int(R.uniform(130, 240)); d.rectangle([x*k, y*k, (x+a)*k, (y+b)*k], outline=v, width=w)
        for i in np.arange(1, a, 1.5): d.line(J((x+i, y-1.4), (x+i, y)), fill=v, width=w); d.line(J((x+i, y+b), (x+i, y+b+1.4)), fill=v, width=w)
    for _ in range(150):                                   # tick / glyph rows
        x, y = R.uniform(0, mm), R.uniform(0, mm)
        for r_ in range(R.integers(1, 5)):
            xx = x
            for _ in range(R.integers(5, 16)): l = R.uniform(.4, 1.8); d.line(J((xx, y+r_*1.7), (xx+l, y+r_*1.7)), fill=int(R.uniform(110, 230)), width=w); xx += l+.7
    return np.asarray(im, np.float32)/255
def noise3(P, freq, seed, octv=2):
    R = np.random.default_rng(seed); out = 0; amp = 1; tot = 0
    for o in range(octv):
        g = R.random((33, 33, 33), np.float32); q = (P*freq*2**o) % 32; i = np.floor(q).astype(int); f = q-i; f = f*f*(3-2*f); i1 = i+1; v = 0
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1): v = v+g[(i[:, 0]+a) % 32, (i[:, 1]+b) % 32, (i[:, 2]+c) % 32]*np.where(a, f[:, 0], 1-f[:, 0])*np.where(b, f[:, 1], 1-f[:, 1])*np.where(c, f[:, 2], 1-f[:, 2])
        out = out+amp*v; tot += amp; amp *= .5
    return out/tot
def line_d(x, y, pts):
    b = np.full(x.shape, 1e9, np.float32)
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        ex, ey = bx-ax, by-ay; t = np.clip(((x-ax)*ex+(y-ay)*ey)/(ex*ex+ey*ey), 0, 1); b = np.minimum(b, (x-ax-t*ex)**2+(y-ay-t*ey)**2)
    return np.sqrt(b)
def blade_sdf(P):
    X, Y, Z = P.T; u20, u90 = P@frame(-20)[0], P@frame(90)[0]; bR, bL = np.full((2, len(P)), 50., np.float32); inR = ((X < -115) & (Y > 560) & (Y < 700)) | ((X < -200) & (Y > 560)); inL = (X > 20) & (Z < -140) & (Y > 560) & ((Z < -186) | (X > 95))
    bR[inR] = sdf_set(u20[inR], Y[inR], (S.BLADE_R, [])); bL[inL] = sdf_set(u90[inL], Y[inL], (S.BLADE_L, [])); return np.minimum(bR, bL)
def blade_parts(bl, X, Y): return (bl & (X < 0) & (Y > 633), bl & (X < 0) & (Y <= 633), bl & (X > 0) & (Y > 622), bl & (X > 0) & (Y <= 622))
def strip_raster(g, s, y0, y1):
    """Face id and barycentrics for atlas rows y0..y1 only, so a 4K bake stays small in memory."""
    uv = g.UV*s-.5; T = uv[g.F]; lo, hi = T[..., 1].min(1), T[..., 1].max(1); fid = np.full((y1-y0, s), -1, np.int32); bc = np.zeros((y1-y0, s, 3), np.float32)
    for f in np.nonzero((hi >= y0) & (lo <= y1-1))[0]:
        a, b, c = T[f]; x0, x1 = max(int(np.floor(T[f, :, 0].min())), 0), min(int(np.ceil(T[f, :, 0].max())), s-1); v0, v1 = max(int(np.floor(lo[f])), y0), min(int(np.ceil(hi[f])), y1-1); d = (b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1])
        if abs(d) < 1e-12 or x1 < x0 or v1 < v0: continue
        x, y = np.arange(x0, x1+1)[None], np.arange(v0, v1+1)[:, None]; v = ((x-a[0])*(c[1]-a[1])-(c[0]-a[0])*(y-a[1]))/d; w = ((b[0]-a[0])*(y-a[1])-(x-a[0])*(b[1]-a[1]))/d; u = 1-v-w; m = (u >= -1e-4) & (v >= -1e-4) & (w >= -1e-4)
        if m.any(): yy, xx = np.nonzero(m); fid[yy+v0-y0, xx+x0] = f; bc[yy+v0-y0, xx+x0] = np.stack([u, v, w], -1)[m]
    return fid, bc
def paint(g, size, old_orm, rows=512):
    s = size; ms = Mesh(g.U, g.weld[g.F]); A, _ = ms.lap(); sn = np.zeros((len(g.U), 3)); sn[g.weld] = g.N        # broad normals: view weights must not react to small bumps
    for _ in range(5): sn = unit(A@sn)
    S5v = sn.copy(); sn = ms.normals()
    for _ in range(25): sn = unit(A@sn)
    uvp = np.clip((g.UV*old_orm.shape[0]).astype(int), 0, old_orm.shape[0]-1); va = np.zeros(len(g.U)); vc = np.zeros(len(g.U)); np.add.at(va, g.weld, old_orm[uvp[:, 1], uvp[:, 0], 0]/255.); np.add.at(vc, g.weld, 1); va /= vc
    for _ in range(10): va = .5*va+.5*(A@va)                          # occlusion is a broad effect: baked scuffs are averaged out
    t = g.P[g.F]*1000.; fn = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]); c = t.mean(1); planes = [np.linalg.svd(fn[q].T@fn[q])[0][:, 0] if q.any() else np.array([0., 0, 1]) for q in blade_parts(blade_sdf(c) < .2, c[:, 0], c[:, 1])]
    ctx = dict(S5v=S5v, sn=sn, va=va, planes=planes, img=[circuit(7), circuit(19)]); full = [np.zeros((s, s, 3), np.uint8) for _ in range(3)]; mask = np.zeros((s, s), bool)
    for y0 in range(0, s, rows):
        a, b = max(y0-1, 0), min(y0+rows+1, s); fid, bc = strip_raster(g, s, a, b); mk = fid >= 0; k = slice(y0-a, y0-a+rows)
        if not mk[k].any(): continue
        for F_, v in zip(full, paint_strip(g, s, fid, bc, mk, **ctx)): q = np.zeros(mk.shape+(3,), np.uint8); q[mk] = v; F_[y0:y0+rows] = q[k]
        mask[y0:y0+rows] = mk[k]
    i = distance_transform_edt(~mask, return_distances=False, return_indices=True); return [F_[i[0], i[1]] for F_ in full]
def paint_strip(g, s, fid2, bc2, mk, S5v, sn, va, planes, img):
    fid, bc = fid2[mk], bc2[mk]; I = g.F[fid]; vi = g.weld[I]; tx = .748*2048/s   # mm / texel
    at = lambda q, I: sum(q[I[:, k]]*bc[:, k:k+1] for k in range(3)).astype(np.float32); lerp = lambda q: at(q, vi)
    P = at(g.P, I)*1000; N = unit(at(g.N, I)); X, Y, Z = P.T; n = len(P); S5, SN = unit(lerp(S5v)), unit(lerp(sn))
    aa = lambda d: smooth(.6*tx, -.6*tx, d)
    fu, fv27, fw = frame(27); tu, tw = P@fu-14, P@fw
    far = np.full(n, 50., np.float32)
    def on(sel, f):
        o = far.copy(); I = np.nonzero(sel)[0]
        for i in np.array_split(I, len(I)//300000+1): o[i] = f(P[i], SN[i])
        return o
    V = lambda spec: (lambda p, q: sdf_views(p, q, spec))
    # --- which texels are arms (so nothing is projected through onto the flank)
    d = {}
    d["head"] = on((Y > 909) & (np.hypot(X-10, Z-25) < 70), lambda p, q: sdf_views(crown(p, True), q, S.HEAD))
    front = (tw > -5) & (np.abs(tu) < 122) & (Y > 615) & (Y < 900)
    d["chest"] = on(front, lambda p, q: chest_sdf(p, q, False))
    ck = on((np.abs(tu) < 118) & (Y > 722) & (Y < 790) & (np.abs(X) < 113), V(S.RIBS)); rib = ck
    # lower arms never carry rib stripes
    rib[(np.abs((P@fu)-14) > 112)] = 50; d["rib"] = rib
    yo = on((Y > 755) & (Y < 960) & (X > -225) & (Z > -185) & ~((Y < 850) & (Z < -120)), V(S.YOKE)); nk = on(Y > 880, V(S.NECK)); nk[Y > 945] = -50
    pu, pv, _ = frame(27, 89); px, py = P@pu, P@pv; off = (Y > 866) & (Y < 935) & (px < -46) & (py < 34) & (py > -40); a, b, c = frame(-40, 45); near = np.nonzero((Y > 866) & (Y < 912) & (px < 5) & (px > -100) & (py > -62) & (py < 40))[0]; off[near] |= (sdf_poly(P[near]@a, P[near]@b, S.TRAP_R2) < 0) & (P[near]@b < 612)    # right trapezius: the left-hand neck views must not reach it
    cl = on(Y > 885, V(S.COLLAR)); cl[off] = 50; nk[off] = 50; bu, bw = P@frame(207)[0], P@frame(207)[2]
    y1 = on((Y > 755) & (tw > 0) & (np.abs(tu) < 125), lambda p, q: np.minimum(sdf_poly(p@fu, p[:, 1], S.YO_L), sdf_poly(p@fu, p[:, 1], S.YO_R)))
    y2 = on((Y > 755) & (bw > 0) & (np.abs(bu+8) < 125), lambda p, q: np.minimum(sdf_poly(p@frame(207)[0], p[:, 1], S.YO_B), sdf_poly(p@frame(207)[0], p[:, 1], S.YO_B2)))
    k1 = smooth(110, 98, np.abs(tu))*(tw > 0)*(Y > 755); k2 = smooth(112, 100, np.abs(bu+8))*(tw <= 0)*(Y > 755); ko = np.maximum(1-k1-k2, 0); yo = yo*ko+np.where(k1 > 0, y1, 0)*k1+np.where(k2 > 0, y2, 0)*k2; yo = np.minimum(yo, cl)
    d["yoke"] = np.maximum(yo, -nk)
    # seen from above: plain red trapezius on both sides; the blue channels end in a point
    q = np.nonzero((Y > 866) & (Y < 935) & ((N[:, 1] > .12) | (Y > 884) | (px > 38)) & (np.abs(tu) < 150) & ((cl > 0) | (px > 56)))[0]
    if len(q):
        a, b, c = frame(-40, 45); u_, v_ = P[q]@a, P[q]@b; r2 = np.where((px[q] < 5) & (py[q] > -62) & (py[q] < 40) & (N[q]@c > -.2), sdf_poly(u_, v_, S.TRAP_R2), 50); tb = np.minimum(*[sdf_poly(px[q], py[q], z) for z in S.TRAP_B])
        a, b, c = frame(60, 45); x, y = px[q], py[q]; left = (x > 38) & (y > -20) & (y < 62)
        t = np.where(x < 0, sdf_poly(x, y, S.TRAP_R), np.where(left, sdf_poly(P[q]@a, P[q]@b, S.TRAP_L), 50)); d["yoke"][q] = np.minimum.reduce([d["yoke"][q], t, r2, tb])
    d["back"] = np.maximum(on((bw > 0) & (np.abs(bu+8) < 108) & (Y > 620) & (Y < 960), lambda p, q: np.where(q@frame(207)[2] > .1, sdf_set(p@frame(207)[0], p[:, 1], S.BACK), 50)), -nk)
    u20, u90 = P@frame(-20)[0], P@frame(90)[0]
    aR = (X < -115) & (Y > 560) & (Y < 700); aL = (X > 60) & (Y > 510) & (Y < 700) & (u90 > 60)
    dR = on(aR, V(S.STRAP_R)); dL = on(aL & (X > 95), V(S.STRAP_L)); inR = aR | ((X < -200) & (Y > 560)); inL = (X > 20) & (Z < -140) & (Y > 560)
    d["strap"] = np.minimum(dR, dL); d["blade"] = blade_sdf(P)
    hR = (X < -88) & (Y > 440) & (Y < 575) & (Z > 40); d["handR"] = np.minimum(on(hR, V(S.HAND_R)), on(hR & (Y > 552), V(S.THUMB_R)))
    ax = np.array([0., .93, -.3675]); c0 = np.array([204., 543., -88.]); ws = (P-c0)@ax; wr = np.linalg.norm(P-c0-ws[:, None]*ax, axis=1)
    lh = (X > 142) & (Y > 440) & (Y < 560) & (Z > -140); d["handL"] = on(lh & (ws < -4), V(S.HAND_L))
    pl = on((X > 120) & (Y > 505) & (Y < 600), V(S.PLATE)); band = np.where((X > 140) & (wr < 48) & (Y > 510) & (Y < 600), np.abs(ws-2.2)-11., 50.)
    watch = np.minimum(pl, band); d["watch"] = watch
    d["shin"] = np.minimum(on((X < -20) & (Y < 315) & (Y > 180), V(S.SHIN_R)), on((X > 20) & (Y < 315) & (Y > 180), V(S.SHIN_L)))
    d["sole"] = np.where(Y < 60, Y-8.2, 50.)
    red = np.minimum.reduce([d[k] for k in ("head", "chest", "rib", "yoke", "back", "strap", "blade", "handR", "handL", "shin", "sole")]); red = np.maximum(red, -watch)
    mr, mw = aa(red), aa(watch)
    # --- engraved accents
    L = far.copy()
    def acc(view, pts, sel, facing=.25):
        u, v, w = frame(*view); q = sel & (N@w > facing); L[q] = np.minimum(L[q], line_d((P@u)[q], (P@v)[q], pts))
    hd = (Y > 960) & (Y < 1030)
    acc((-62.5, 0), [(16,1016),(26,1015.5),(37,1011),(47,1003.5),(56,993.5),(63.5,981)], hd); acc((-62.5, 0), [(22,1011.5),(31,1010),(40,1004),(49,995),(57,983.5)], hd)
    acc((57.5, 0), [(-3,1018.5),(-13,1017.5),(-25,1013),(-36,1004.5),(-45,993),(-51,981)], hd); acc((57.5, 0), [(-8,1014.5),(-18,1011.5),(-28,1005),(-37,995),(-44,984.5)], hd)
    acc((-20, 0), [(-209,650),(-200,653.5),(-190,654),(-175,650.5),(-160,643),(-145,634.5),(-141,634)], aR); acc((-80, 0), [(28,646),(42,652.5),(58,654.5),(70,651),(82,643),(92,630)], aR, .5)
    acc((-20, 0), [(-168,603),(-150,602),(-130,597.5)], aR); acc((-80, 0), [(74,603),(90,602.5),(102,598),(109,593)], aR, .5)
    acc((90, 0), [(116,621),(130,626.5),(150,633),(170,636.3),(185,633)], aL); acc((90, 0), [(103,579.5),(120,583.5),(143,587.5)], aL)
    engr = smooth(.62, .2, L)*mr
    # --- base cloth
    nz = noise3(P/1000, 9., 3); nz2 = noise3(P/1000, 26., 5); fine = noise3(P/1000, 140., 8, 1)
    K = 10; tr = np.zeros(n, np.float32)
    az = np.degrees(np.arctan2(N[:, 0], N[:, 2])); horiz = np.hypot(N[:, 0], N[:, 2])
    for i in range(6):
        c = i*60+17.; da = np.abs((az-c+180) % 360-180); q = (da < 30) & (horiz > .35); wq = smooth(30, 24, da[q])*smooth(.35, .6, horiz[q]); u, v, w = frame(c)
        a = (P[q]@u*K+i*811) % 2560; b = ((1100-Y[q])*K+i*397) % 2560; tr[q] = np.maximum(tr[q], wq*map_coordinates(img[i % 2], [b, a], order=1, mode="wrap"))
    patch = smooth(.40, .56, noise3(P/1000, 13., 21))*(.45+.55*smooth(.3, .6, nz2)); hands = ((Y > 430) & (Y < 552) & (np.abs(X) > 95)); patch = np.maximum(patch, .34*smooth(.35, .5, nz2)+.10)
    patch = patch*np.where(hands, .35, 1)*np.where(Y > 912, .10, 1)
    tr0 = tr*smooth(.38, .55, noise3(P/1000, 14., 77))*smooth(-1.2, -2.4, red)*np.where(np.minimum(d["yoke"], d["chest"]) < 0, 1, 0)*(Y < 925); clear = smooth(.6, 1.6, red)*smooth(.5, 1.5, watch); tr = tr*patch*clear
    ao = lerp(va[:, None])[:, 0].astype(np.float32)
    aof = smooth(.42, .92, ao)
    blue = C("#292E9C")*(.90+.20*nz)[:, None]; blue = blue*(1-.10*(1-smooth(-.5, .6, N[:, 1])))[:, None]
    blue = blue+(C("#3238A8")-C("#2A309F"))*smooth(.45, .75, nz2)[:, None]*.6
    blue = blue.astype(np.float32); alb = blue*(1-.85*tr[:, None])+C("#4F8DF0")*(.85*tr[:, None]); alb *= (.62+.38*aof)[:, None]
    rough = .53+.09*(nz-.5)+.10*(nz2-.5)-.06*tr+.05*(1-aof); metal = np.full(n, .04, np.float32)
    # red panels: slightly warm vermilion with a thin dark reveal line around them
    rc = C("#DA321A")*(.95+.10*nz)[:, None]*(.70+.30*aof)[:, None]; bl = d["blade"] < .2
    rc += (C("#FF8A4A")-rc)*(.5*tr0)[:, None]
    rc[bl] = (C("#D6301A")*(.97+.06*nz[bl])[:, None]); rc = rc*(1-.45*engr)[:, None]
    rev = smooth(.8, .45, red)*(1-mr)*(d["sole"] > 3)*(~bl); alb = alb*(1-.5*rev)[:, None]
    alb = alb*(1-mr)[:, None]+rc*mr[:, None]; rough = rough*(1-mr)+mr*(.54+.06*(nz2-.5)+.12*(d["sole"] < 1)); rough[bl] = .42+.05*nz2[bl]
    # watch: brushed white-silver cuff, thin red channel
    ch = np.abs(ws-3.2)-.55; mc = aa(ch)*(band < 0)*(pl > .5); rim = smooth(-1.4, -.4, band)*(pl > .5)
    sc = C("#D9DCE4")*(.93+.10*nz2)[:, None]; sc = sc*(1-mc)[:, None]+C("#C22A20")*mc[:, None]
    wrev = smooth(1.2, .3, watch)*(1-mw); alb = alb*(1-.6*wrev)[:, None]; alb = alb*(1-mw)[:, None]+sc*mw[:, None]; rough = rough*(1-mw)+mw*(.26+.05*nz2); metal = metal*(1-mw)+mw*(.75*(1-mc)+.05*mc)
    q8 = lambda x: np.clip(np.round(x), 0, 255).astype(np.uint8); Aout = q8(alb)
    ao2 = np.clip(.35+.65*ao, 0, 1)*(1-.25*rev)*(1-.25*engr); Oout = q8(np.c_[ao2*255, np.clip(rough, .2, .7)*255, metal*255])
    # --- height (mm) -> tangent normals
    flat = ~bl & (d["sole"] > 1); bev = .9*smooth(-.1, -3.4, d["blade"])*bl
    h = bev+.55*smooth(.25, -.85, red)*flat-.12*smooth(.6, .2, np.abs(red-.4))*flat-.30*smooth(.9, .25, L)*mr-.05*tr+.5*smooth(.2, -.8, watch)-.3*smooth(.9, .4, np.abs(ch))*(band < 0)*(pl > .5)
    H = np.zeros(mk.shape, np.float32); H[mk] = h; Pm = np.zeros(mk.shape+(3,), np.float32); Pm[mk] = P
    yy, xx = (q.astype(np.int32) for q in np.nonzero(mk))
    def side(ax_, o):                                       # neighbour texel, or the texel itself across an island border
        y2, x2 = (yy, np.clip(xx+o, 0, s-1)) if ax_ else (np.clip(yy+o, 0, len(mk)-1), xx); D = Pm[y2, x2]-P; k = mk[y2, x2] & (np.abs(D).sum(1) < 4*tx); D[~k] = 0; dh_ = np.where(k, H[y2, x2]-h, 0).astype(np.float32); return D, dh_, k
    def diff2(ax_):
        a, ha, ka = side(ax_, 1); b, hb, kb = side(ax_, -1); den = np.maximum(ka.astype(np.float32)+kb, 1); a -= b; a /= den[:, None]; return (ha-hb)/den, a
    (hu, Pu), (hv, Pv) = diff2(1), diff2(0); del H, Pm, yy, xx
    a, b, c = (Pu*Pu).sum(1), (Pu*Pv).sum(1), (Pv*Pv).sum(1); det = np.maximum(a*c-b*b, 1e-6)
    G = Pu*((c*hu-b*hv)/det)[:, None]+Pv*((a*hv-b*hu)/det)[:, None]; G -= N*(G*N).sum(1, keepdims=True); gl = np.linalg.norm(G, axis=1, keepdims=True); G *= np.minimum(1, 1.1/np.maximum(gl, 1e-6))
    G = G.astype(np.float32); del Pu, Pv, hu, hv, a, b, c, det, gl
    T = at(g.T[:, :3], I); T = unit(T-N*(T*N).sum(1, keepdims=True)); w4 = g.T[I[:, 0], 3]; B = np.cross(N, T)*w4[:, None]
    # shading base: broad normals under the markings, true planes on the blades, so mesh facets never show
    kz = np.maximum.reduce([smooth(9, 5, np.abs(d[k_])) for k_ in ("head", "chest", "shin", "yoke")]+[smooth(4, 2, np.abs(d["rib"])), .8*smooth(1, -1, d["watch"])]); kz = np.maximum(kz, .35*(~bl)*(d["watch"] > 3)*(np.minimum(d["handR"], d["handL"]) > 12)); kz *= smooth(.5, .85, (N*S5).sum(1)); kz[(Y > 885) & (Y < 945) & (np.minimum(cl, 50) < 6) & (d["head"] > 5)] = 0
    Nb = N+(S5-N)*kz[:, None]
    for q, pn in zip(blade_parts(bl, X, Y), planes):
        if not q.any(): continue
        f = N[q]@pn; far_ = smooth(.55, .7, np.abs(f)); Nb[q] += (np.sign(f)[:, None]*pn-Nb[q])*far_[:, None]
    Nb = unit(Nb); G = G+N-Nb
    Nw = unit(N-G); nm = np.c_[(Nw*T).sum(1), (Nw*B).sum(1), np.maximum((Nw*N).sum(1), .15)]
    nm[:, :2] += ((np.c_[noise3(P/1000, 420., 31, 1), noise3(P/1000, 420., 32, 1)]-.5)*.05*(1-mw)[:, None])
    nm = unit(nm)
    return Aout, Oout, q8(nm*127.5+127.5)
def jpeg(g, k, arr, q=95):
    f = io.BytesIO(); Image.fromarray(arr).save(f, "JPEG", quality=q, subsampling=0, optimize=True); im = g.j["images"][g.slot[k]]; im["mimeType"] = "image/jpeg"; g.views[im["bufferView"]] = bytearray(f.getvalue())

def main(size=4096):
    raw = subprocess.run(["git", "-C", str(ROOT), "show", "bb14404:models/spiderman_2099.glb"], capture_output=True, check=True).stdout
    out = ROOT/"models"/"spiderman_2099.glb"; out.write_bytes(raw); g = GLB(str(out)); orm = g.image("orm")
    P = refine_geometry(g.U, g.weld[g.F]); P[:, 1] -= P[:, 1].min(); g.set_positions(P); smooth_normals(g)
    a, o, n = paint(g, size, orm); jpeg(g, "albedo", a); g.set_image("orm", np.asarray(Image.fromarray(o).resize((2048, 2048), Image.BILINEAR)))
    g.set_image("normal", n); g.set_image("emissive", np.zeros((64, 64, 3), np.uint8)); g.save(str(out)); print("wrote", out, round(out.stat().st_size/1e6, 1), "MB")
if __name__ == "__main__": main(*map(int, sys.argv[1:]))
