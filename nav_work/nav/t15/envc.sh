# t15 env for tracker replay with the t15 vpy build (VPYD overrides)
export VPY_DIR=${VPYD:-/Users/samsung-pc/MicroduckLab/nav_work/nav/t15/vpy_t15} COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 NET=Be7f NETCACHE=/Users/samsung-pc/MicroduckLab/nav_work/nav/t13e/cache_Be7f FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py ORACLE=none
export R=/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs
