import zipfile

z = zipfile.ZipFile(r"D:\chickenverse_project\ChickenAct.zip", "r")
names = z.namelist()
print("Total entries:", len(names))

# Top-level entries
top = sorted(set(n.split("/")[0] for n in names if n))
print("Top-level entries:", top[:30])

# Folders at depth 1
depth1 = sorted(set(n.split("/")[1] for n in names if len(n.split("/")) > 1 and n.split("/")[1]))
print("Depth-1 folders:", depth1[:30])

# MP4 count
mp4_count = sum(1 for n in names if n.lower().endswith(".mp4"))
print("MP4 count:", mp4_count)

# First 20 entries
print("\nFirst 20 entries:")
for n in names[:20]:
    print(" ", n)

# Look for any non-mp4 files (splits, metadata, etc.)
non_mp4 = [n for n in names if not n.lower().endswith(".mp4") and not n.endswith("/")]
print(f"\nNon-MP4 files ({len(non_mp4)}):")
for n in non_mp4[:30]:
    print(" ", n)
