Parallel workers now use the current folder. They stayed in the folder in which they had
started, so after `os.chdir` a function that opens a file by a relative path could read
the wrong one, and results for the disk cache were saved in the first folder.
