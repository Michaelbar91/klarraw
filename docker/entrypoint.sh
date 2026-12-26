#!/bin/sh
# Laeuft als der Benutzer PUID:PGID (Unraid: nobody:users), damit die Ergebnisse ihm gehoeren.
set -eu
umask "${UMASK:-002}"
mkdir -p "$KLARRAW_DATA"
if [ "$(id -u)" = 0 ]; then
  chown -R "$PUID:$PGID" "$KLARRAW_DATA"
  exec setpriv --reuid "$PUID" --regid "$PGID" --clear-groups --no-new-privs -- "$@"
fi
exec "$@"
