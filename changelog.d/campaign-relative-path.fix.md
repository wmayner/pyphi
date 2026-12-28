A campaign that was opened with a relative path can be used after `os.chdir`. It looked for
its folder in the new location, where it found no results and wrote failed ones.
